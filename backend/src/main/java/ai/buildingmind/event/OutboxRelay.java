package ai.buildingmind.event;

import java.sql.Connection;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.time.OffsetDateTime;
import java.util.List;

import javax.sql.DataSource;

import org.postgresql.PGConnection;
import org.postgresql.PGNotification;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.ApplicationEventPublisher;
import org.springframework.context.SmartLifecycle;
import org.springframework.jdbc.core.simple.JdbcClient;
import org.springframework.stereotype.Component;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.databind.node.ObjectNode;

/**
 * Delivers ops.outbox (AD-6): waits for PostgreSQL's NOTIFY bm_outbox, publishes each unpublished row as a
 * {@link DomainEvent} in id order and then marks it. It also looks every {@value #WAIT_MS} ms, so an event is
 * delivered even when its notification was missed. A crash between publishing and marking repeats the event.
 * One backend instance is assumed: with several, an event reaches the streams of only one of them.
 */
@Component
@ConditionalOnProperty("bm.events.relay-enabled")
class OutboxRelay implements SmartLifecycle {

    private static final Logger LOG = LoggerFactory.getLogger(OutboxRelay.class);
    private static final String TYPE_PREFIX = "ai.buildingmind.";
    private static final int WAIT_MS = 5000;
    private static final int STEP_MS = 500;
    private static final int BATCH = 100;

    private final DataSource dataSource;
    private final JdbcClient jdbc;
    private final TransactionTemplate tx;
    private final ApplicationEventPublisher publisher;
    private final JsonMapper json;
    private volatile Thread thread;

    OutboxRelay(DataSource dataSource, JdbcClient jdbc, PlatformTransactionManager txManager,
                ApplicationEventPublisher publisher, JsonMapper json) {
        this.dataSource = dataSource;
        this.jdbc = jdbc;
        this.tx = new TransactionTemplate(txManager);
        this.publisher = publisher;
        this.json = json;
    }

    @Override
    public void start() {
        Thread t = Thread.ofPlatform().name("outbox-relay").daemon().unstarted(this::run);
        thread = t;   // before the start: run() ends at once if it does not find itself running
        launch(t);
    }

    void launch(Thread t) {
        t.start();
    }

    @Override
    public void stop() {
        Thread t = thread;
        thread = null;
        if (t != null) {
            t.interrupt();
            try {
                t.join(5000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
    }

    @Override
    public boolean isRunning() {
        return thread != null;
    }

    private void run() {
        while (isRunning()) {
            try (Connection c = dataSource.getConnection(); Statement s = c.createStatement()) {
                s.execute("LISTEN bm_outbox");
                try {
                    PGConnection pg = c.unwrap(PGConnection.class);
                    while (isRunning()) {
                        while (isRunning() && deliverBatch() == BATCH) {
                            LOG.debug("a full batch was delivered; looking for more");
                        }
                        awaitNotification(pg);
                    }
                } finally {
                    s.execute("UNLISTEN bm_outbox");   // the connection goes back to the pool
                }
            } catch (SQLException | RuntimeException e) {
                if (isRunning()) {
                    LOG.warn("Outbox relay interrupted, retrying: {}", e.toString());
                    pause();
                }
            }
        }
    }

    /** Returns on a notification, after WAIT_MS, or soon after stop(). */
    private void awaitNotification(PGConnection pg) throws SQLException {
        for (int waited = 0; isRunning() && waited < WAIT_MS; waited += STEP_MS) {
            PGNotification[] arrived = pg.getNotifications(STEP_MS);
            if (arrived != null && arrived.length > 0) {
                return;
            }
        }
    }

    private static void pause() {
        try {
            Thread.sleep(1000);
        } catch (InterruptedException e) {
            // stop(): the loop condition ends the thread
        }
    }

    private record Row(long id, DomainEvent event) {
    }

    private int deliverBatch() {
        return tx.execute(status -> {
            List<Row> rows = jdbc.sql("""
                            SELECT id, event_id, event_type, source, subject, payload::text AS payload, traceparent, created_at
                              FROM ops.outbox WHERE published_at IS NULL
                             ORDER BY id LIMIT :batch FOR UPDATE SKIP LOCKED
                            """)
                    .param("batch", BATCH)
                    .query((rs, i) -> new Row(rs.getLong("id"), event(rs)))
                    .list();
            for (Row row : rows) {
                try {
                    publisher.publishEvent(row.event());
                } catch (RuntimeException e) {   // a faulty listener must not block the events behind this one
                    LOG.error("A listener failed on event {} ({})", row.event().id(), row.event().type(), e);
                }
            }
            if (!rows.isEmpty()) {
                jdbc.sql("UPDATE ops.outbox SET published_at = now() WHERE id IN (:ids)")
                        .param("ids", rows.stream().map(Row::id).toList())
                        .update();
            }
            return rows.size();
        });
    }

    /** The CloudEvent of a row (contracts/events/cloudevent.schema.json); absent optional members are left out. */
    private DomainEvent event(ResultSet rs) throws SQLException {
        String id = rs.getString("event_id");
        String type = rs.getString("event_type");
        String traceparent = rs.getString("traceparent");
        JsonNode data = json.readTree(rs.getString("payload"));
        ObjectNode e = json.createObjectNode();
        e.put("specversion", "1.0").put("id", id).put("source", rs.getString("source")).put("type", type);
        if (rs.getString("subject") != null) {
            e.put("subject", rs.getString("subject"));
        }
        e.put("time", rs.getObject("created_at", OffsetDateTime.class).toInstant().toString());
        e.put("datacontenttype", "application/json");
        e.put("dataschema", type.substring(TYPE_PREFIX.length()) + ".schema.json");
        if (traceparent != null) {
            e.put("traceparent", traceparent);
        }
        e.set("data", data);
        return new DomainEvent(id, type, traceparent, data, e);
    }
}
