package edu.iu.heartdisease.util;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;

// Minimal CSV writer used for all result tables
public final class Csv implements AutoCloseable {
    private final PrintWriter out;

    public Csv(Path file, String... header) throws IOException {
        if (file.getParent() != null) Files.createDirectories(file.getParent());
        out = new PrintWriter(Files.newBufferedWriter(file, StandardCharsets.UTF_8));
        row((Object[]) header);
    }

    public void row(Object... cells) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < cells.length; i++) {
            if (i > 0) sb.append(',');
            Object c = cells[i];
            String s = (c instanceof Double d) ? String.format(Locale.ROOT, "%.6f", d) : String.valueOf(c);
            if (s.contains(",") || s.contains("\"")) s = "\"" + s.replace("\"", "\"\"") + "\"";
            sb.append(s);
        }
        out.println(sb);
    }

    @Override
    public void close() {
        out.close();
    }
}
