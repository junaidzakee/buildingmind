/**
 * Cross-cutting infrastructure used by every module: error model (RFC 9457 with a
 * stable code), trace ids, API constants. Contains no business logic.
 */
@ApplicationModule(type = ApplicationModule.Type.OPEN)
package ai.buildingmind.shared;

import org.springframework.modulith.ApplicationModule;
