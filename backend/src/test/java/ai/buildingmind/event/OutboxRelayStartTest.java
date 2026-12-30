package ai.buildingmind.event;

import java.sql.SQLException;
import java.util.concurrent.atomic.AtomicInteger;

import javax.sql.DataSource;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/** The relay must keep running even when its thread is faster than start(). */
class OutboxRelayStartTest {

    @Test
    void aThreadThatRunsBeforeStartReturnsKeepsRunning() throws Exception {
        AtomicInteger connections = new AtomicInteger();
        DataSource dataSource = mock(DataSource.class);
        when(dataSource.getConnection()).thenAnswer(call -> {
            connections.incrementAndGet();
            throw new SQLException("no database in this test");
        });
        OutboxRelay relay = new OutboxRelay(dataSource, null, null, null, null) {
            @Override
            void launch(Thread t) {
                super.launch(t);
                try {
                    t.join(500);   // the new thread runs first; it waits 1 s after the refused connection
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                assertThat(t.isAlive()).isTrue();
            }
        };
        try {
            relay.start();
            assertThat(connections).hasPositiveValue();
        } finally {
            relay.stop();
        }
        assertThat(relay.isRunning()).isFalse();
    }
}
