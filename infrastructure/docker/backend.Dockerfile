# BuildingMind backend image. Build context: repository root (the build needs
# infrastructure/database/migrations and contracts/ as well as backend/).
#   docker compose --profile app build backend
# Base images are pinned by digest; update deliberately.

FROM maven:3.9-eclipse-temurin-21@sha256:99e61abcff91a9b1333463bd8451fb18495d6eba9250ac66a338b518f8278320 AS build
WORKDIR /src
COPY backend/pom.xml backend/pom.xml
RUN mvn -B -q -f backend/pom.xml dependency:go-offline
COPY infrastructure/database/migrations infrastructure/database/migrations
COPY contracts/dataset-mappings/dataset-mapping.schema.json contracts/dataset-mappings/dataset-mapping.schema.json
COPY backend/src backend/src
RUN mvn -B -q -o -f backend/pom.xml -DskipTests package \
 && cp backend/target/backend-*.jar /app.jar

FROM eclipse-temurin:21-jre-alpine@sha256:5d7689f47d670aca766b9503a70bccc2d73b4eb9221ae8f714ae958313c4ce70
RUN addgroup -S app && adduser -S -G app app \
 && mkdir -p /var/lib/buildingmind/uploads && chown app:app /var/lib/buildingmind/uploads
COPY --from=build /app.jar /opt/buildingmind/backend.jar
USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=30 \
  CMD wget -qO- http://127.0.0.1:8080/actuator/health/readiness | grep -q '"UP"' || exit 1
ENTRYPOINT ["java", "-XX:MaxRAMPercentage=75", "-jar", "/opt/buildingmind/backend.jar"]
