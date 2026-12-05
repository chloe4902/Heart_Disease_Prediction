package edu.iu.heartdisease.preprocessing;
import edu.iu.heartdisease.util.Csv;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public final class DataAnalysis {

    private DataAnalysis() {}

    // Positive-class rate per consecutive block of rows: exposes data that is sorted by label
    public static void rowOrderAudit(Instances data, int blocks, Path out) throws Exception {
        int yes = DataPreparation.positiveIndex(data);
        int size = (int) Math.ceil(data.numInstances() / (double) blocks);
        System.out.println("-- Row-order audit (Yes-rate per block of " + size + " rows)");
        try (Csv csv = new Csv(out, "Block", "Rows", "Yes_Count", "Yes_Rate")) {
            for (int b = 0; b < blocks; b++) {
                int from = b * size, to = Math.min(data.numInstances(), from + size), n = 0, y = 0;
                for (int i = from; i < to; i++) { n++; if ((int) data.instance(i).classValue() == yes) y++; }
                double rate = n == 0 ? 0 : (double) y / n;
                csv.row(b, n, y, rate);
                System.out.printf("   block %d: rows=%d yes=%d rate=%.3f%n", b, n, y, rate);
            }
        }
    }

    public static void missingReport(Instances data, Path out) throws Exception {
        System.out.println("-- Missing values");
        try (Csv csv = new Csv(out, "Attribute", "Missing", "Missing_Pct")) {
            int total = 0;
            for (int a = 0; a < data.numAttributes(); a++) {
                int m = data.attributeStats(a).missingCount;
                total += m;
                csv.row(data.attribute(a).name(), m, 100.0 * m / data.numInstances());
                if (m > 0) System.out.printf("   %-24s %5d (%.2f%%)%n", data.attribute(a).name(), m, 100.0 * m / data.numInstances());
            }
            System.out.println("   total missing cells: " + total);
        }
    }

    public static int totalMissing(Instances data) {
        int total = 0;
        for (int a = 0; a < data.numAttributes(); a++) total += data.attributeStats(a).missingCount;
        return total;
    }

    // Descriptive statistics per numeric attribute, incl. IQR-rule outlier counts
    public static void numericSummary(Instances data, Path out) throws Exception {
        try (Csv csv = new Csv(out, "Attribute", "N", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max", "Outliers_IQR")) {
            for (int a = 0; a < data.numAttributes(); a++) {
                Attribute att = data.attribute(a);
                if (!att.isNumeric() || a == data.classIndex()) continue;
                double[] v = values(data, a);
                double q1 = quantile(v, .25), med = quantile(v, .5), q3 = quantile(v, .75), iqr = q3 - q1;
                int out1 = 0;
                for (double x : v) if (x < q1 - 1.5 * iqr || x > q3 + 1.5 * iqr) out1++;
                csv.row(att.name(), v.length, mean(v), std(v), v[0], q1, med, q3, v[v.length - 1], out1);
            }
        }
    }

    /**
     * Association of every feature with the target.
     * numeric: Cohen's d between classes + point-biserial r; nominal: Cramer's V.
     */
    public static void targetAssociation(Instances data, Path out) throws Exception {
        int yes = DataPreparation.positiveIndex(data);
        try (Csv csv = new Csv(out, "Attribute", "Type", "Effect_Size", "Measure")) {
            for (int a = 0; a < data.numAttributes(); a++) {
                if (a == data.classIndex()) continue;
                Attribute att = data.attribute(a);
                if (att.isNumeric()) {
                    List<Double> pos = new ArrayList<>(), neg = new ArrayList<>();
                    for (Instance i : data) if (!i.isMissing(a)) ((int) i.classValue() == yes ? pos : neg).add(i.value(a));
                    double[] p = pos.stream().mapToDouble(Double::doubleValue).toArray();
                    double[] n = neg.stream().mapToDouble(Double::doubleValue).toArray();
                    double pooled = Math.sqrt(((p.length - 1) * sq(std(p)) + (n.length - 1) * sq(std(n))) / (p.length + n.length - 2));
                    csv.row(att.name(), "numeric", (mean(p) - mean(n)) / pooled, "Cohens_d");
                } else {
                    csv.row(att.name(), "nominal", cramersV(data, a), "Cramers_V");
                }
            }
        }
    }

    // Verification

    // Split check: class proportions must match the full data (stratification) and sizes must add up
    public static void verifySplit(Instances full, Instances train, Instances test, Path out) throws Exception {
        System.out.println("-- Verify stratified split");
        if (train.numInstances() + test.numInstances() != full.numInstances())
            throw new IllegalStateException("train+test != full data");
        try (Csv csv = new Csv(out, "Class", "Full_Pct", "Train_Pct", "Test_Pct", "Max_Abs_Diff_pp")) {
            for (int c = 0; c < full.numClasses(); c++) {
                double f = pct(full, c), tr = pct(train, c), te = pct(test, c);
                double diff = Math.max(Math.abs(f - tr), Math.abs(f - te));
                csv.row(full.classAttribute().value(c), f, tr, te, diff);
                System.out.printf("   %-4s full=%.2f%% train=%.2f%% test=%.2f%%%n", full.classAttribute().value(c), f, tr, te);
                if (diff > 0.1) throw new IllegalStateException("Split is not stratified for class " + c + " (diff " + diff + " pp)");
            }
        }
    }

    /**
     * Imputation check: (1) no missing values remain, (2) imputation did not distort the distribution:
     * mean shift (in std units), std ratio and max change in category proportion, before vs after on TRAIN.
     */
    public static void verifyImputation(Instances trainBefore, Instances trainAfter,
                                        Instances testBefore, Instances testAfter, Path out) throws Exception {
        System.out.println("-- Verify imputation");
        if (totalMissing(trainAfter) != 0 || totalMissing(testAfter) != 0)
            throw new IllegalStateException("Missing values remain after imputation");
        if (trainBefore.numInstances() != trainAfter.numInstances() || testBefore.numInstances() != testAfter.numInstances())
            throw new IllegalStateException("Imputation changed the number of rows");
        System.out.println("   missing after imputation: train=0 test=0, row counts unchanged");

        try (Csv csv = new Csv(out, "Attribute", "Type", "Missing_Train", "Check_1", "Check_2")) {
            for (int a = 0; a < trainBefore.numAttributes(); a++) {
                if (a == trainBefore.classIndex()) continue;
                Attribute att = trainBefore.attribute(a);
                int miss = trainBefore.attributeStats(a).missingCount;
                if (att.isNumeric()) {
                    double[] b = values(trainBefore, a), f = values(trainAfter, a);
                    double shift = (mean(f) - mean(b)) / std(b);
                    double ratio = std(f) / std(b);
                    csv.row(att.name(), "numeric", miss, shift, ratio);   // Check_1 = mean shift (sd), Check_2 = std ratio
                    if (Math.abs(shift) > 0.05 || ratio < 0.95)
                        throw new IllegalStateException("Imputation distorted " + att.name() + " (shift=" + shift + ", ratio=" + ratio + ")");
                } else {
                    double maxDiff = 0;
                    double[] pb = proportions(trainBefore, a), pa = proportions(trainAfter, a);
                    for (int k = 0; k < pb.length; k++) maxDiff = Math.max(maxDiff, Math.abs(pa[k] - pb[k]));
                    csv.row(att.name(), "nominal", miss, maxDiff, "");        // Check_1 = max proportion change
                    if (maxDiff > 0.01)
                        throw new IllegalStateException("Imputation distorted " + att.name() + " (max prop change " + maxDiff + ")");
                }
            }
        }
        System.out.println("   distribution checks passed (mean shift <= 0.05 sd, std ratio >= 0.95, category change <= 1pp)");
    }

    /**
     * Train-vs-test distribution check: two-sample Kolmogorov-Smirnov D for numeric features
     * (5% critical value 1.36*sqrt((n+m)/(nm))) and max category-proportion gap for nominal ones (flag at 3 standard errors).
     * Warning only: with random splits a few 5% exceedances are expected by chance.
     */
    public static void verifyTrainTestDistribution(Instances train, Instances test, Path out) throws Exception {
        System.out.println("-- Verify train/test distribution");
        int flagged = 0;
        try (Csv csv = new Csv(out, "Attribute", "Type", "Statistic", "Critical_5pct", "Flag")) {
            for (int a = 0; a < train.numAttributes(); a++) {
                if (a == train.classIndex()) continue;
                Attribute att = train.attribute(a);
                if (att.isNumeric()) {
                    double[] x = values(train, a), y = values(test, a);
                    double d = ks(x, y), crit = 1.36 * Math.sqrt((x.length + y.length) / (double) (x.length * y.length));
                    boolean flag = d > crit;
                    if (flag) flagged++;
                    csv.row(att.name(), "numeric_KS_D", d, crit, flag);
                } else {
                    double[] p = proportions(train, a), q = proportions(test, a);
                    double gap = 0;
                    for (int k = 0; k < p.length; k++) gap = Math.max(gap, Math.abs(p[k] - q[k]));
                    double critP = 3.0 * Math.sqrt(0.25 * (1.0 / train.numInstances() + 1.0 / test.numInstances()));
                    csv.row(att.name(), "nominal_max_gap", gap, critP, gap > critP);
                    if (gap > critP) flagged++;
                }
            }
        }
        System.out.println("   attributes flagged at the 5% level: " + flagged + " (expected by chance: ~1 of 20)");
    }

    // Statistics

    private static double pct(Instances d, int c) {
        int n = 0;
        for (Instance i : d) if ((int) i.classValue() == c) n++;
        return 100.0 * n / d.numInstances();
    }

    static double[] values(Instances d, int a) {
        double[] v = d.attributeToDoubleArray(a);
        v = Arrays.stream(v).filter(x -> !Double.isNaN(x)).toArray();
        Arrays.sort(v);
        return v;
    }

    private static double[] proportions(Instances d, int a) {
        int k = d.attribute(a).numValues();
        double[] c = new double[k];
        double n = 0;
        for (Instance i : d) if (!i.isMissing(a)) { c[(int) i.value(a)]++; n++; }
        for (int j = 0; j < k; j++) c[j] /= n;
        return c;
    }

    private static double mean(double[] v) { double s = 0; for (double x : v) s += x; return s / v.length; }

    private static double std(double[] v) {
        double m = mean(v), s = 0;
        for (double x : v) s += (x - m) * (x - m);
        return Math.sqrt(s / (v.length - 1));
    }

    private static double sq(double x) { return x * x; }

    // v must be sorted
    private static double quantile(double[] v, double q) {
        double pos = q * (v.length - 1);
        int lo = (int) Math.floor(pos), hi = (int) Math.ceil(pos);
        return v[lo] + (pos - lo) * (v[hi] - v[lo]);
    }

    // Two-sample KS statistic; both arrays sorted
    private static double ks(double[] x, double[] y) {
        int i = 0, j = 0;
        double d = 0;
        while (i < x.length && j < y.length) {
            double v = Math.min(x[i], y[j]);
            while (i < x.length && x[i] <= v) i++;
            while (j < y.length && y[j] <= v) j++;
            d = Math.max(d, Math.abs((double) i / x.length - (double) j / y.length));
        }
        return d;
    }

    private static double cramersV(Instances d, int a) {
        int r = d.attribute(a).numValues(), c = d.numClasses();
        double[][] t = new double[r][c];
        double n = 0;
        for (Instance i : d) if (!i.isMissing(a)) { t[(int) i.value(a)][(int) i.classValue()]++; n++; }
        double[] rs = new double[r], cs = new double[c];
        for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) { rs[i] += t[i][j]; cs[j] += t[i][j]; }
        double chi = 0;
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++) {
                double e = rs[i] * cs[j] / n;
                if (e > 0) chi += sq(t[i][j] - e) / e;
            }
        return Math.sqrt(chi / (n * Math.min(r - 1, c - 1)));
    }
}
