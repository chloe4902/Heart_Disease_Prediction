package edu.iu.heartdisease.evaluation;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.meta.FilteredClassifier;
import weka.core.Instances;
import weka.core.SerializationHelper;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Random;

/**
 * Step 4 - manual stratified 10-fold cross-validation with per-fold metrics and timings,
 * holdout evaluation, and binary model serialization (DECISIONTREE, RANDOMFOREST)
 */
public final class CrossValidationRunner {

    // Mean and sd of one metric over folds 
    public record Stat(double mean, double std) {
        static Stat of(double[] v) {
            double m = 0;
            for (double x : v) m += x;
            m /= v.length;
            double s = 0;
            for (double x : v) s += (x - m) * (x - m);
            return new Stat(m, v.length > 1 ? Math.sqrt(s / (v.length - 1)) : 0);
        }
        @Override public String toString() { return String.format(Locale.ROOT, "%.4f±%.4f", mean, std); }
    }

    public record Result(String name, Stat accuracy, Stat precision, Stat recall, Stat f1, Stat auc, Stat mcc,
                         double trainMsPerFold, double predictMsPerFold) {}

    public record Holdout(double accuracy, double precision, double recall, double f1, double auc, double mcc,
                          double trainMs, double predictMs, double[][] confusion, Classifier trainedModel) {}

    private CrossValidationRunner() {}

    public static Result crossValidate(String name, Classifier prototype, Instances data,
                                       int folds, long seed, int positive) throws Exception {
        Random rnd = new Random(seed);
        Instances rd = new Instances(data);
        rd.randomize(rnd);
        rd.stratify(folds); // each fold keeps the 80/20 class ratio

        double[] acc = new double[folds], pre = new double[folds], rec = new double[folds],
                f1 = new double[folds], auc = new double[folds], mcc = new double[folds];
        double trainNs = 0, predNs = 0;

        for (int i = 0; i < folds; i++) {
            Instances train = rd.trainCV(folds, i, rnd);
            Instances test = rd.testCV(folds, i);
            Classifier c = AbstractClassifier.makeCopy(prototype);

            long t0 = System.nanoTime();
            c.buildClassifier(train);
            long t1 = System.nanoTime();
            Evaluation ev = new Evaluation(train);
            ev.evaluateModel(c, test);
            long t2 = System.nanoTime();

            trainNs += t1 - t0;
            predNs += t2 - t1;
            acc[i] = ev.pctCorrect() / 100.0;
            pre[i] = nz(ev.precision(positive));
            rec[i] = nz(ev.recall(positive));
            f1[i] = nz(ev.fMeasure(positive));
            auc[i] = nz(ev.areaUnderROC(positive));
            mcc[i] = nz(ev.matthewsCorrelationCoefficient(positive));
        }
        return new Result(name, Stat.of(acc), Stat.of(pre), Stat.of(rec), Stat.of(f1), Stat.of(auc), Stat.of(mcc),
                trainNs / 1e6 / folds, predNs / 1e6 / folds);
    }

    // Fit on the whole training set, score the untouched hold-out test set, and return the trained model
    public static Holdout holdout(Classifier prototype, Instances train, Instances test, int positive) throws Exception {
        Classifier c = AbstractClassifier.makeCopy(prototype);
        long t0 = System.nanoTime();
        c.buildClassifier(train);
        long t1 = System.nanoTime();
        Evaluation ev = new Evaluation(train);
        ev.evaluateModel(c, test);
        long t2 = System.nanoTime();
        return new Holdout(ev.pctCorrect() / 100.0, nz(ev.precision(positive)), nz(ev.recall(positive)),
                nz(ev.fMeasure(positive)), nz(ev.areaUnderROC(positive)), nz(ev.matthewsCorrelationCoefficient(positive)),
                (t1 - t0) / 1e6, (t2 - t1) / 1e6, ev.confusionMatrix(), c);
    }

    // Serializes a trained model to a named binary file (unwrapping if an outer filter is non-serializable)
    public static void saveBinaryModel(Classifier model, Path outFile) throws Exception {
        if (outFile.getParent() != null) Files.createDirectories(outFile.getParent());
        Classifier current = model;
        while (true) {
            try {
                SerializationHelper.write(outFile.toAbsolutePath().toString(), current);
                return;
            } catch (java.io.NotSerializableException nse) {
                if (current instanceof FilteredClassifier fc) {
                    current = fc.getClassifier();
                } else {
                    throw nse;
                }
            }
        }
    }

    private static double nz(double v) { return Double.isNaN(v) ? 0.0 : v; }
}
