package ai.buildingmind.dataset;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.multipart.MultipartFile;

import ai.buildingmind.shared.ApiException;

/**
 * Stores uploaded dataset files under {datasets-dir}/{dataset_id}/. File names are
 * restricted to a safe character set and allowed extensions; files are never
 * overwritten. The backend never parses uploads (ARCHITECTURE section 10).
 */
@Component
class DatasetStorage {

    private static final Pattern SAFE_NAME = Pattern.compile("^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$");

    private final Path root;
    private final Set<String> allowedExtensions;

    DatasetStorage(@Value("${bm.storage.datasets-dir}") String root,
                   @Value("${bm.storage.allowed-extensions}") List<String> allowedExtensions) {
        this.root = Path.of(root).toAbsolutePath().normalize();
        this.allowedExtensions = allowedExtensions.stream()
                .map(e -> e.trim().toLowerCase(Locale.ROOT))
                .collect(Collectors.toUnmodifiableSet());
    }

    record StoredFile(String fileName, String storagePath, long sizeBytes, String sha256) {
    }

    /** Checks a client-supplied file name and returns it, or throws VALIDATION_FAILED. */
    String checkName(String original) {
        String name = original == null ? "" : Path.of(original).getFileName().toString();
        int dot = name.lastIndexOf('.');
        String ext = dot < 0 ? "" : name.substring(dot + 1).toLowerCase(Locale.ROOT);
        if (!SAFE_NAME.matcher(name).matches() || name.contains("..") || !allowedExtensions.contains(ext)) {
            throw ApiException.validation("File name not allowed: '" + original + "'",
                    List.of(new ApiException.FieldError("files",
                            "use letters, digits, '.', '_' or '-' and one of: " + allowedExtensions)));
        }
        return name;
    }

    StoredFile store(String datasetId, MultipartFile file) throws IOException {
        String name = checkName(file.getOriginalFilename());
        Path dir = root.resolve(datasetId).normalize();
        Path target = dir.resolve(name).normalize();
        if (!target.startsWith(root)) {
            throw ApiException.validation("Invalid file path", List.of());
        }
        Files.createDirectories(dir);
        MessageDigest sha;
        try {
            sha = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
        long size;
        try (InputStream in = file.getInputStream();
             OutputStream out = new DigestOutputStream(
                     Files.newOutputStream(target, StandardOpenOption.CREATE_NEW), sha)) {
            size = in.transferTo(out);
        } catch (FileAlreadyExistsException e) {
            throw ApiException.conflict("File '" + name + "' already exists for dataset '" + datasetId + "'");
        }
        return new StoredFile(name, root.relativize(target).toString(), size, HexFormat.of().formatHex(sha.digest()));
    }

    /** Best-effort removal of a dataset's upload folder after a failed registration. */
    void deleteQuietly(String datasetId) {
        Path dir = root.resolve(datasetId).normalize();
        if (!dir.startsWith(root) || dir.equals(root) || !Files.isDirectory(dir)) {
            return;
        }
        try (Stream<Path> paths = Files.walk(dir)) {
            paths.sorted(Comparator.reverseOrder()).forEach(p -> {
                try {
                    Files.deleteIfExists(p);
                } catch (IOException ignored) {
                    // best effort
                }
            });
        } catch (IOException ignored) {
            // best effort
        }
    }
}
