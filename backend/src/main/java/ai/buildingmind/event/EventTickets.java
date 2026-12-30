package ai.buildingmind.event;

import java.security.SecureRandom;
import java.time.Duration;
import java.time.Instant;
import java.util.Base64;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

/** Single-use, short-lived tickets that open the event stream (EventSource cannot send a bearer token). */
@Component
class EventTickets {

    record Ticket(String ticket, Instant expiresAt) {
    }

    private static final SecureRandom RANDOM = new SecureRandom();

    private final Map<String, Instant> open = new ConcurrentHashMap<>();
    private final Duration ttl;

    EventTickets(@Value("${bm.events.ticket-ttl}") Duration ttl) {
        this.ttl = ttl;
    }

    Ticket issue() {
        Instant now = Instant.now();
        open.values().removeIf(expiry -> !expiry.isAfter(now));
        byte[] secret = new byte[32];
        RANDOM.nextBytes(secret);
        var ticket = new Ticket(Base64.getUrlEncoder().withoutPadding().encodeToString(secret), now.plus(ttl));
        open.put(ticket.ticket(), ticket.expiresAt());
        return ticket;
    }

    /** True once, before the ticket expires. */
    boolean redeem(String ticket) {
        Instant expiry = open.remove(ticket);
        return expiry != null && expiry.isAfter(Instant.now());
    }
}
