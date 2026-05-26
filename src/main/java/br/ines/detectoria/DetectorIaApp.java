package br.ines.detectoria;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.regex.Pattern;

public final class DetectorIaApp {
    private static final Path CLONE_DIR = Path.of("clonados");
    private static final Path REPORT_DIR = Path.of("relatorios");
    private static final Path REPORT_FILE = REPORT_DIR.resolve("relatorio_ia.csv");
    private static final int STRONG_WEIGHT = 10;
    private static final int MEDIUM_WEIGHT = 3;
    private static final long MAX_TEXT_FILE_BYTES = 5L * 1024L * 1024L;

    private static final List<String> STRONG_SIGNALS = List.of(
            "openai",
            "api.openai.com",
            "chatgpt",
            "anthropic",
            "claude",
            "gemini",
            "generativelanguage.googleapis.com",
            "huggingface",
            "ollama",
            "llama.cpp",
            "onnxruntime",
            "tensorflow",
            "tflite",
            "torch",
            "libtorch",
            "whisper.cpp",
            "ggml",
            "gguf",
            "/v1/chat/completions",
            "/v1/embeddings"
    );

    private static final List<Pattern> MEDIUM_PATTERNS = List.of(
            word("llm"),
            word("embedding"),
            word("embeddings"),
            word("inference"),
            word("prompt"),
            word("model_name"),
            word("ai_model"),
            word("ai_api_key")
    );

    private static final Set<String> MODEL_EXTENSIONS = Set.of(
            ".onnx",
            ".tflite",
            ".pt",
            ".pth",
            ".gguf",
            ".safetensors"
    );

    private DetectorIaApp() {
    }

    public static void main(String[] args) {
        int exitCode = new DetectorIaApp().run(args);
        if (exitCode != 0) {
            System.exit(exitCode);
        }
    }

    int run(String[] args) {
        CliOptions options;
        try {
            options = CliOptions.parse(args);
        } catch (IllegalArgumentException e) {
            System.err.println(e.getMessage());
            printUsage();
            return 2;
        }

        try {
            Files.createDirectories(CLONE_DIR);
            Files.createDirectories(REPORT_DIR);

            List<String> repoUrls = readRepositoryList(options.inputFile());
            List<RepoResult> results = analyzeRepositories(repoUrls, options.threads());
            writeCsv(results, REPORT_FILE);
            System.out.println("Relatorio gerado em " + REPORT_FILE);
            return 0;
        } catch (IOException e) {
            System.err.println("Falha ao executar detector: " + e.getMessage());
            return 1;
        }
    }

    private static void printUsage() {
        System.err.println("Uso: java -jar detector-ia.jar repositorios.txt [--threads N]");
    }

    private static List<String> readRepositoryList(Path inputFile) throws IOException {
        List<String> repos = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(inputFile, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String trimmed = line.trim();
                if (!trimmed.isEmpty() && !trimmed.startsWith("#")) {
                    repos.add(trimmed);
                }
            }
        }
        return repos;
    }

    private static List<RepoResult> analyzeRepositories(List<String> repoUrls, int threads) throws IOException {
        ExecutorService executor = Executors.newFixedThreadPool(threads);
        try {
            List<Future<RepoResult>> futures = new ArrayList<>();
            for (String repoUrl : repoUrls) {
                futures.add(executor.submit(new RepoTask(repoUrl)));
            }

            List<RepoResult> results = new ArrayList<>();
            for (Future<RepoResult> future : futures) {
                try {
                    results.add(future.get());
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new IOException("Execucao interrompida", e);
                } catch (Exception e) {
                    String message = e.getCause() == null ? e.getMessage() : e.getCause().getMessage();
                    results.add(RepoResult.error("", "", "ERRO_ANALISE", Objects.toString(message, "")));
                }
            }
            return results;
        } finally {
            executor.shutdownNow();
        }
    }

    private static void writeCsv(List<RepoResult> results, Path output) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(output, StandardCharsets.UTF_8)) {
            writer.write("repo_url,repo_name,language_hint,status_ia,score,strong_hits,medium_hits,model_files,false_positive_hits,evidence_files,error");
            writer.newLine();
            for (RepoResult result : results) {
                writer.write(String.join(",",
                        csv(result.repoUrl()),
                        csv(result.repoName()),
                        csv(result.languageHint()),
                        csv(result.statusIa()),
                        Integer.toString(result.score()),
                        Integer.toString(result.strongHits()),
                        Integer.toString(result.mediumHits()),
                        Integer.toString(result.modelFiles()),
                        Integer.toString(result.falsePositiveHits()),
                        csv(String.join(" | ", result.evidenceFiles())),
                        csv(result.error())
                ));
                writer.newLine();
            }
        }
    }

    private static String csv(String value) {
        String safe = value == null ? "" : value;
        if (safe.contains(",") || safe.contains("\"") || safe.contains("\n") || safe.contains("\r")) {
            return "\"" + safe.replace("\"", "\"\"") + "\"";
        }
        return safe;
    }

    private record RepoTask(String repoUrl) implements Callable<RepoResult> {
        @Override
        public RepoResult call() {
            String repoName = repoNameFromUrl(repoUrl);
            Path repoPath = CLONE_DIR.resolve(repoName);
            try {
                CloneResult cloneResult = cloneIfNeeded(repoUrl, repoPath);
                if (!cloneResult.success()) {
                    return RepoResult.error(repoUrl, repoName, "ERRO_CLONE", cloneResult.error());
                }
                return analyzeRepo(repoUrl, repoName, repoPath);
            } catch (Exception e) {
                return RepoResult.error(repoUrl, repoName, "ERRO_ANALISE", Objects.toString(e.getMessage(), e.toString()));
            }
        }
    }

    private static CloneResult cloneIfNeeded(String repoUrl, Path repoPath) throws IOException, InterruptedException {
        if (Files.isDirectory(repoPath)) {
            return CloneResult.ok();
        }

        ProcessBuilder processBuilder = new ProcessBuilder("git", "clone", "--depth", "1", repoUrl, repoPath.toString());
        processBuilder.redirectErrorStream(true);
        Process process = processBuilder.start();
        boolean finished = process.waitFor(Duration.ofMinutes(10).toMillis(), java.util.concurrent.TimeUnit.MILLISECONDS);
        if (!finished) {
            process.destroyForcibly();
            return CloneResult.error("Timeout ao clonar repositorio");
        }

        String output = new String(process.getInputStream().readAllBytes(), StandardCharsets.UTF_8).trim();
        if (process.exitValue() != 0) {
            return CloneResult.error(output.isBlank() ? "git clone falhou" : output);
        }
        return CloneResult.ok();
    }

    private static RepoResult analyzeRepo(String repoUrl, String repoName, Path repoPath) throws IOException {
        AnalysisAccumulator accumulator = new AnalysisAccumulator(repoPath);
        Files.walkFileTree(repoPath, new SimpleFileVisitor<>() {
            @Override
            public FileVisitResult preVisitDirectory(Path dir, BasicFileAttributes attrs) {
                if (!dir.equals(repoPath) && shouldIgnoreDirectory(dir.getFileName().toString())) {
                    return FileVisitResult.SKIP_SUBTREE;
                }
                return FileVisitResult.CONTINUE;
            }

            @Override
            public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) {
                accumulator.inspect(file, attrs);
                return FileVisitResult.CONTINUE;
            }
        });
        return accumulator.toResult(repoUrl, repoName);
    }

    private static boolean shouldIgnoreDirectory(String name) {
        String lower = name.toLowerCase(Locale.ROOT);
        return lower.equals(".git")
                || lower.equals("build")
                || lower.startsWith("cmake-build-")
                || lower.equals("dist")
                || lower.equals("target")
                || lower.equals("node_modules")
                || lower.equals("vendor")
                || lower.equals("third_party")
                || lower.equals("__pycache__")
                || lower.equals(".cache");
    }

    private static String repoNameFromUrl(String repoUrl) {
        String normalized = repoUrl.strip();
        int hash = normalized.indexOf('#');
        if (hash >= 0) {
            normalized = normalized.substring(0, hash);
        }
        while (normalized.endsWith("/") || normalized.endsWith("\\")) {
            normalized = normalized.substring(0, normalized.length() - 1);
        }
        int slash = Math.max(normalized.lastIndexOf('/'), normalized.lastIndexOf(':'));
        String name = slash >= 0 ? normalized.substring(slash + 1) : normalized;
        if (name.endsWith(".git")) {
            name = name.substring(0, name.length() - 4);
        }
        name = name.replaceAll("[^A-Za-z0-9._-]", "_");
        return name.isBlank() ? "repo" : name;
    }

    private static Pattern word(String value) {
        return Pattern.compile("(?i)(?<![A-Za-z0-9_])" + Pattern.quote(value) + "(?![A-Za-z0-9_])");
    }

    private static final class AnalysisAccumulator {
        private final Path repoPath;
        private final Set<String> evidenceFiles = Collections.synchronizedSet(new LinkedHashSet<>());
        private int strongHits;
        private int mediumHits;
        private int modelFiles;
        private int falsePositiveHits;
        private boolean hasC;
        private boolean hasCpp;

        private AnalysisAccumulator(Path repoPath) {
            this.repoPath = repoPath;
        }

        private void inspect(Path file, BasicFileAttributes attrs) {
            String relative = normalize(repoPath.relativize(file));
            String lower = relative.toLowerCase(Locale.ROOT);
            updateLanguageHint(lower);

            if (isFalsePositivePath(lower)) {
                falsePositiveHits++;
                evidenceFiles.add(relative + " ignorado");
                return;
            }

            if (hasModelExtension(lower)) {
                modelFiles++;
                evidenceFiles.add(relative + " [arquivo_modelo]");
                return;
            }

            if (attrs.size() > MAX_TEXT_FILE_BYTES) {
                return;
            }

            try {
                byte[] bytes = Files.readAllBytes(file);
                if (looksBinary(bytes)) {
                    return;
                }
                String content = new String(bytes, StandardCharsets.UTF_8);
                inspectContent(relative, content.toLowerCase(Locale.ROOT), content);
            } catch (IOException ignored) {
                // Falhas isoladas de leitura nao derrubam a analise do repositorio.
            }
        }

        private void updateLanguageHint(String lowerPath) {
            if (lowerPath.endsWith(".c") || lowerPath.endsWith(".h")) {
                hasC = true;
            }
            if (lowerPath.endsWith(".cc") || lowerPath.endsWith(".cpp") || lowerPath.endsWith(".cxx")
                    || lowerPath.endsWith(".hpp") || lowerPath.endsWith(".hh") || lowerPath.endsWith(".hxx")) {
                hasCpp = true;
            }
        }

        private void inspectContent(String relative, String lowerContent, String originalContent) {
            int strongInFile = 0;
            for (String signal : STRONG_SIGNALS) {
                if (lowerContent.contains(signal)) {
                    strongInFile++;
                }
            }

            int mediumInFile = 0;
            for (Pattern pattern : MEDIUM_PATTERNS) {
                if (pattern.matcher(originalContent).find()) {
                    mediumInFile++;
                }
            }

            if (strongInFile > 0) {
                strongHits += strongInFile;
                evidenceFiles.add(relative + " [forte:" + strongInFile + "]");
            }
            if (mediumInFile > 0) {
                mediumHits += mediumInFile;
                evidenceFiles.add(relative + " [medio:" + mediumInFile + "]");
            }
        }

        private RepoResult toResult(String repoUrl, String repoName) {
            int score = strongHits * STRONG_WEIGHT + modelFiles * STRONG_WEIGHT + mediumHits * MEDIUM_WEIGHT;
            String status;
            if (score >= 10) {
                status = "PROVAVEL_USA_IA";
            } else if (score > 0) {
                status = "INCONCLUSIVO";
            } else {
                status = "PROVAVEL_NAO_USA_IA";
            }

            List<String> sortedEvidence = new ArrayList<>(evidenceFiles);
            sortedEvidence.sort(Comparator.naturalOrder());
            return new RepoResult(repoUrl, repoName, languageHint(), status, score, strongHits, mediumHits,
                    modelFiles, falsePositiveHits, sortedEvidence, "");
        }

        private String languageHint() {
            if (hasC && hasCpp) {
                return "C/C++";
            }
            if (hasCpp) {
                return "C++";
            }
            if (hasC) {
                return "C";
            }
            return "";
        }

        private static boolean isFalsePositivePath(String lowerPath) {
            String fileName = lowerPath.substring(lowerPath.lastIndexOf('/') + 1);
            return fileName.equals("claude.md")
                    || fileName.equals("agents.md")
                    || lowerPath.startsWith(".github/copilot")
                    || lowerPath.contains("/.github/copilot")
                    || lowerPath.contains("coding-agent")
                    || lowerPath.contains("coding_agent")
                    || lowerPath.contains("agente-de-codificacao")
                    || lowerPath.contains("agente_de_codificacao")
                    || lowerPath.contains("codex");
        }

        private static boolean hasModelExtension(String lowerPath) {
            for (String extension : MODEL_EXTENSIONS) {
                if (lowerPath.endsWith(extension)) {
                    return true;
                }
            }
            return false;
        }

        private static boolean looksBinary(byte[] bytes) {
            int limit = Math.min(bytes.length, 8192);
            for (int i = 0; i < limit; i++) {
                if (bytes[i] == 0) {
                    return true;
                }
            }
            return false;
        }

        private static String normalize(Path path) {
            return path.toString().replace('\\', '/');
        }
    }

    private record CloneResult(boolean success, String error) {
        private static CloneResult ok() {
            return new CloneResult(true, "");
        }

        private static CloneResult error(String error) {
            return new CloneResult(false, error);
        }
    }

    private record RepoResult(
            String repoUrl,
            String repoName,
            String languageHint,
            String statusIa,
            int score,
            int strongHits,
            int mediumHits,
            int modelFiles,
            int falsePositiveHits,
            List<String> evidenceFiles,
            String error
    ) {
        private static RepoResult error(String repoUrl, String repoName, String statusIa, String error) {
            return new RepoResult(repoUrl, repoName, "", statusIa, 0, 0, 0, 0, 0, List.of(), error);
        }
    }

    private record CliOptions(Path inputFile, int threads) {
        private static CliOptions parse(String[] args) {
            if (args.length < 1) {
                throw new IllegalArgumentException("Arquivo de entrada nao informado.");
            }

            Path inputFile = Path.of(args[0]);
            int threads = Runtime.getRuntime().availableProcessors();

            for (int i = 1; i < args.length; i++) {
                if ("--threads".equals(args[i])) {
                    if (i + 1 >= args.length) {
                        throw new IllegalArgumentException("Valor ausente para --threads.");
                    }
                    try {
                        threads = Integer.parseInt(args[++i]);
                    } catch (NumberFormatException e) {
                        throw new IllegalArgumentException("--threads deve ser um inteiro positivo.");
                    }
                    if (threads <= 0) {
                        throw new IllegalArgumentException("--threads deve ser um inteiro positivo.");
                    }
                } else {
                    throw new IllegalArgumentException("Argumento desconhecido: " + args[i]);
                }
            }

            return new CliOptions(inputFile, threads);
        }
    }
}
