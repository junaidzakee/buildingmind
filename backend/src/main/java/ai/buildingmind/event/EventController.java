package ai.buildingmind.event;

import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import ai.buildingmind.security.Roles;
import ai.buildingmind.shared.Api;
import ai.buildingmind.shared.ApiException;
import ai.buildingmind.shared.ErrorCode;

/** Live updates (contract operations createEventTicket and streamEvents). */
@RestController
@RequestMapping(Api.V1 + "/events")
class EventController {

    private final EventTickets tickets;
    private final EventStreams streams;

    EventController(EventTickets tickets, EventStreams streams) {
        this.tickets = tickets;
        this.streams = streams;
    }

    @PostMapping("/ticket")
    @PreAuthorize(Roles.VIEWER)
    @ResponseStatus(HttpStatus.CREATED)
    EventTickets.Ticket ticket() {
        return tickets.issue();
    }

    /** Open to anyone in SecurityConfig: the ticket, issued to a logged-in user, is the credential. */
    @GetMapping(path = "/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    SseEmitter stream(@RequestParam("ticket") String ticket,
                      @RequestParam(name = "building_id", required = false) String buildingId) {
        if (!tickets.redeem(ticket)) {
            throw new ApiException(ErrorCode.UNAUTHORIZED, "The ticket is unknown, used or expired");
        }
        return streams.open(buildingId);
    }
}
