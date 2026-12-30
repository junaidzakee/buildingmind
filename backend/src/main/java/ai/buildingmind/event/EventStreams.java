package ai.buildingmind.event;

import java.io.IOException;
import java.time.Duration;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.SmartLifecycle;
import org.springframework.context.event.EventListener;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/**
 * The open Server-Sent Event streams. Each has its own queue and virtual thread, so a slow browser delays
 * neither the relay nor other browsers; one that falls {@value #QUEUE} events behind is disconnected and
 * reloads its lists when it reconnects.
 */
@Component
class EventStreams implements SmartLifecycle {

    private static final Logger LOG = LoggerFactory.getLogger(EventStreams.class);
    private static final int QUEUE = 256;

    private final Set<Stream> streams = ConcurrentHashMap.newKeySet();
    private final Duration heartbeat;
    private volatile boolean running;

    EventStreams(@Value("${bm.events.heartbeat}") Duration heartbeat) {
        this.heartbeat = heartbeat;
    }

    SseEmitter open(String buildingId) {
        var stream = new Stream(buildingId);
        stream.emitter.onCompletion(stream::close);
        stream.emitter.onTimeout(stream::close);
        stream.emitter.onError(e -> stream.close());
        streams.add(stream);
        stream.thread = Thread.ofVirtual().name("event-stream").start(stream::run);
        return stream.emitter;
    }

    @EventListener
    void on(DomainEvent event) {
        for (Stream stream : streams) {
            stream.offer(event);
        }
    }

    @Override
    public void start() {
        running = true;
    }

    /** Ends the streams first, or the web server's graceful shutdown would wait for them. */
    @Override
    public void stop() {
        running = false;
        streams.forEach(Stream::close);
    }

    @Override
    public boolean isRunning() {
        return running;
    }

    private final class Stream {

        private final SseEmitter emitter = new SseEmitter(0L);   // no time limit: heartbeats find dead clients
        private final BlockingQueue<DomainEvent> queue = new ArrayBlockingQueue<>(QUEUE);
        private final String buildingId;
        private volatile Thread thread;
        private volatile boolean closed;

        Stream(String buildingId) {
            this.buildingId = buildingId;
        }

        void offer(DomainEvent event) {
            if (buildingId != null && !buildingId.equals(event.data().path("building_id").asString(""))) {
                return;
            }
            if (!queue.offer(event)) {
                LOG.warn("An event stream fell {} events behind and is closed", QUEUE);
                close();
            }
        }

        void run() {
            try {
                emitter.send(SseEmitter.event().comment("connected"));
                while (!closed) {
                    DomainEvent event = queue.poll(heartbeat.toMillis(), TimeUnit.MILLISECONDS);
                    emitter.send(event == null ? SseEmitter.event().comment("keep-alive")
                            : SseEmitter.event().id(event.id()).data(event.envelope(), MediaType.APPLICATION_JSON));
                }
            } catch (IOException | IllegalStateException | InterruptedException e) {
                LOG.debug("Event stream ended: {}", e.toString());   // the browser left, or close()
            } finally {
                streams.remove(this);
                emitter.complete();
            }
        }

        void close() {
            closed = true;
            streams.remove(this);
            Thread t = thread;
            if (t != null) {
                t.interrupt();
            }
        }
    }
}
