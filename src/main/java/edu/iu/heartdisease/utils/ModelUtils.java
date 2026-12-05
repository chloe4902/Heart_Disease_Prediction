package edu.iu.heartdisease.utils;
import java.io.BufferedReader;
import java.io.File;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.meta.FilteredClassifier;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;

/**
 * Shared utility methods for loading ARFF datasets (supporting both relative and
 * absolute paths), wrapping Weka classifiers with leakage-free in-fold missing-value
 * imputation, running 10-fold stratified cross-validation and holdout evaluation,
 * saving binary model files, and exporting results/confusion matrices/comparisons to CSV
 */

public class ModelUtils {

    public static final String DEFAULT_CLEAN_PATH = "data/processed/heart_disease_clean.arff";
    public static final String DEFAULT_TRAIN_PATH = "data/processed/heart_disease_train.arff";
    public static final String DEFAULT_TEST_PATH = "data/processed/heart_disease_test.arff";
    public static final String DEFAULT_MODEL_DIR = "saved_models";
    public static final int RANDOM_SEED = 42;
    public static final int NUM_FOLDS = 10;

    // Holds evaluation metrics, confusion matrices (CV & Holdout), and timing measurements for a single model run
    public static class ModelResult {
        public String modelName;
        public String stage;
        public double cvAccuracy;
        public double cvPrecisionYes;
        public double cvRecallYes;
        public double cvF1Yes;
        public double cvWeightedF1;
        public double cvRocAuc;
        public double testAccuracy;
        public double testPrecisionYes;
        public double testRecallYes;
        public double testF1Yes;
        public double testRocAuc;
        public long trainTimeMs;
        public long predictTimeMs;
        public long cvTimeMs;
        public long tp;
        public long fp;
        public long tn;
        public long fn;
        public long testTp;
        public long testFp;
        public long testTn;
        public long testFn;
        public String binaryPath;
        public String notes;

        public ModelResult(String modelName, String stage) {
            this.modelName = modelName;
            this.stage = stage;
            this.binaryPath = "";
            this.notes = "";
        }
    }

    // Loads an ARFF dataset from either a relative or an absolute file path and sets the last attribute (Heart Disease Status) as the class index
    public static Instances loadArff(String filePath) throws Exception {
        Path path = Paths.get(filePath).toAbsolutePath().normalize();
        File file = path.toFile();
        if (!file.exists() || !file.isFile()) {
            throw new IllegalArgumentException("ARFF file not found: " + path);
        }
        DataSource source = new DataSource(file.getAbsolutePath());
        Instances data = source.getDataSet();
        if (data.classIndex() == -1) {
            data.setClassIndex(data.numAttributes() - 1);
        }
        return data;
    }

    /**
     * Returns the verified index of the positive class ("Yes") in the target attribute.
     * Throws an explicit error if "Yes" is absent so class mapping can never silently flip.
     */
    public static int getPositiveClassIndex(Instances data) {
        int idx = data.classAttribute().indexOfValue("Yes");
        if (idx < 0) {
            throw new IllegalStateException(
                    "Positive class label 'Yes' not found in target attribute: " + data.classAttribute());
        }
        return idx;
    }

    // Safely converts NaN or infinite metrics to 0.0
    public static double safeMetric(double value) {
        return Double.isNaN(value) || Double.isInfinite(value) ? 0.0 : value;
    }

    /**
     * Wraps any Weka classifier inside a FilteredClassifier with ReplaceMissingValues
     * so missing-value imputation (mean for numeric, mode for nominal) is ALWAYS fitted
     * strictly inside each CV training fold or strictly on trainData during holdout.
     */
    public static Classifier wrapWithInFoldImputation(Classifier base) throws Exception {
        FilteredClassifier fc = new FilteredClassifier();
        fc.setFilter(new ReplaceMissingValues());
        fc.setClassifier(AbstractClassifier.makeCopy(base));
        return fc;
    }

    /**
     * Serializes a trained Weka classifier to disk. If an intermediate matrix-backed
     * filter (e.g., PrincipalComponents holding an MTJ UpperSymmDenseMatrix) is not
     * serializable, unwraps FilteredClassifier layers until a serializable classifier
     * is reached.
     */
    private static void saveWekaBinary(Classifier model, File binFile) throws Exception {
        Classifier current = model;
        while (true) {
            try {
                SerializationHelper.write(binFile.getAbsolutePath(), current);
                return;
            } catch (java.io.NotSerializableException nse) {
                if (current instanceof FilteredClassifier) {
                    current = ((FilteredClassifier) current).getClassifier();
                } else {
                    throw nse;
                }
            }
        }
    }

    /**
     * Trains a Weka classifier (automatically wrapped with leakage-free in-fold
     * ReplaceMissingValues) on trainData, measures build and prediction time on
     * testData, saves the serialized binary model file, and runs 10-fold stratified
     * cross-validation on cleanData.
     */
    public static ModelResult evaluateWekaModel(
            Classifier classifier,
            Instances cleanData,
            Instances trainData,
            Instances testData,
            String modelName,
            String stage,
            String binaryFileName,
            String modelDirPath,
            String notes) throws Exception {

        ModelResult result = new ModelResult(modelName, stage);
        result.notes = (notes == null ? "" : notes) + " [in-fold ReplaceMissingValues]";
        int yesIdx = getPositiveClassIndex(cleanData);

        // Wrap classifier so imputation is fitted strictly on training data / training folds
        Classifier leakFreePipeline = wrapWithInFoldImputation(classifier);

        // 1. Train on stratified training set and measure model building runtime
        Classifier trainedModel = AbstractClassifier.makeCopy(leakFreePipeline);
        long tBuildStart = System.nanoTime();
        trainedModel.buildClassifier(trainData);
        long tBuildEnd = System.nanoTime();
        result.trainTimeMs = (tBuildEnd - tBuildStart) / 1_000_000L;

        // 2. Save serialized binary model file (e.g., DECISIONTREE)
        if (binaryFileName != null && !binaryFileName.isEmpty()) {
            File outDir = Paths.get(modelDirPath).toAbsolutePath().normalize().toFile();
            if (!outDir.exists()) {
                outDir.mkdirs();
            }
            File binFile = new File(outDir, binaryFileName);
            saveWekaBinary(trainedModel, binFile);
            result.binaryPath = binFile.getPath();
        }

        // 3. Evaluate on stratified holdout test set and measure prediction runtime
        Evaluation testEval = new Evaluation(trainData);
        long tPredStart = System.nanoTime();
        for (int i = 0; i < testData.numInstances(); i++) {
            Instance inst = testData.instance(i);
            testEval.evaluateModelOnceAndRecordPrediction(trainedModel, inst);
        }
        long tPredEnd = System.nanoTime();
        result.predictTimeMs = (tPredEnd - tPredStart) / 1_000_000L;

        result.testAccuracy = testEval.pctCorrect();
        result.testPrecisionYes = safeMetric(testEval.precision(yesIdx));
        result.testRecallYes = safeMetric(testEval.recall(yesIdx));
        result.testF1Yes = safeMetric(testEval.fMeasure(yesIdx));
        result.testRocAuc = safeMetric(testEval.areaUnderROC(yesIdx));
        result.testTp = Math.round(testEval.numTruePositives(yesIdx));
        result.testFp = Math.round(testEval.numFalsePositives(yesIdx));
        result.testTn = Math.round(testEval.numTrueNegatives(yesIdx));
        result.testFn = Math.round(testEval.numFalseNegatives(yesIdx));

        // 4. Perform 10-fold stratified cross-validation on cleanData (imputation fitted per fold)
        Evaluation cvEval = new Evaluation(cleanData);
        Classifier cvModel = AbstractClassifier.makeCopy(leakFreePipeline);
        long tCvStart = System.nanoTime();
        cvEval.crossValidateModel(cvModel, cleanData, NUM_FOLDS, new Random(RANDOM_SEED));
        long tCvEnd = System.nanoTime();
        result.cvTimeMs = (tCvEnd - tCvStart) / 1_000_000L;

        result.cvAccuracy = cvEval.pctCorrect();
        result.cvPrecisionYes = safeMetric(cvEval.precision(yesIdx));
        result.cvRecallYes = safeMetric(cvEval.recall(yesIdx));
        result.cvF1Yes = safeMetric(cvEval.fMeasure(yesIdx));
        result.cvRocAuc = safeMetric(cvEval.areaUnderROC(yesIdx));
        result.tp = Math.round(cvEval.numTruePositives(yesIdx));
        result.fp = Math.round(cvEval.numFalsePositives(yesIdx));
        result.tn = Math.round(cvEval.numTrueNegatives(yesIdx));
        result.fn = Math.round(cvEval.numFalseNegatives(yesIdx));

        // Compute weighted F1 safely even when one class has zero predicted positives
        double precNo = (result.tn + result.fn) == 0 ? 0.0 : result.tn / (double) (result.tn + result.fn);
        double recNo = (result.tn + result.fp) == 0 ? 0.0 : result.tn / (double) (result.tn + result.fp);
        double f1No = (precNo + recNo) == 0.0 ? 0.0 : 2.0 * precNo * recNo / (precNo + recNo);
        double total = result.tp + result.fp + result.tn + result.fn;
        result.cvWeightedF1 = total == 0.0 ? 0.0
                : ((result.tp + result.fn) * result.cvF1Yes + (result.tn + result.fp) * f1No) / total;

        return result;
    }

    /**
     * Computes exact ROC-AUC via the Mann-Whitney U rank sum statistic with tie
     * averaging from binary true labels (0/1) and predicted positive probabilities.
     */
    public static double computeRocAuc(int[] yTrue, double[] yProb) {
        int n = yTrue.length;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        java.util.Arrays.sort(order, (a, b) -> Double.compare(yProb[a], yProb[b]));

        long posCount = 0;
        long negCount = 0;
        for (int y : yTrue) {
            if (y == 1) posCount++;
            else negCount++;
        }
        if (posCount == 0 || negCount == 0) {
            return 0.5;
        }

        double sumPosRanks = 0.0;
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && Double.compare(yProb[order[j + 1]], yProb[order[i]]) == 0) {
                j++;
            }
            double avgRank = 0.5 * (i + 1 + j + 1);
            for (int k = i; k <= j; k++) {
                if (yTrue[order[k]] == 1) {
                    sumPosRanks += avgRank;
                }
            }
            i = j + 1;
        }
        return (sumPosRanks - (posCount * (posCount + 1.0) / 2.0)) / (posCount * (double) negCount);
    }

    // Populates a ModelResult's 10-fold CV metrics from out-of-fold predictions
    public static void populateCvMetrics(ModelResult result, int[] yTrue, int[] yPred, double[] yProb) {
        long tp = 0, fp = 0, tn = 0, fn = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (yTrue[i] == 1 && yPred[i] == 1) tp++;
            else if (yTrue[i] == 0 && yPred[i] == 1) fp++;
            else if (yTrue[i] == 0 && yPred[i] == 0) tn++;
            else fn++;
        }
        int total = yTrue.length;
        double acc = (tp + tn) * 100.0 / total;
        double precYes = (tp + fp) == 0 ? 0.0 : tp / (double) (tp + fp);
        double recYes = (tp + fn) == 0 ? 0.0 : tp / (double) (tp + fn);
        double f1Yes = (precYes + recYes) == 0.0 ? 0.0 : 2.0 * precYes * recYes / (precYes + recYes);

        double precNo = (tn + fn) == 0 ? 0.0 : tn / (double) (tn + fn);
        double recNo = (tn + fp) == 0 ? 0.0 : tn / (double) (tn + fp);
        double f1No = (precNo + recNo) == 0.0 ? 0.0 : 2.0 * precNo * recNo / (precNo + recNo);

        double weightedF1 = ((tp + fn) * f1Yes + (tn + fp) * f1No) / total;

        result.cvAccuracy = acc;
        result.cvPrecisionYes = precYes;
        result.cvRecallYes = recYes;
        result.cvF1Yes = f1Yes;
        result.cvWeightedF1 = weightedF1;
        result.cvRocAuc = computeRocAuc(yTrue, yProb);
        result.tp = tp;
        result.fp = fp;
        result.tn = tn;
        result.fn = fn;
    }

    // Populates holdout test metrics and confusion matrix from test predictions
    public static void populateTestMetrics(ModelResult result, int[] yTrue, int[] yPred, double[] yProb) {
        long tp = 0, fp = 0, tn = 0, fn = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (yTrue[i] == 1 && yPred[i] == 1) tp++;
            else if (yTrue[i] == 0 && yPred[i] == 1) fp++;
            else if (yTrue[i] == 0 && yPred[i] == 0) tn++;
            else fn++;
        }
        double acc = (tp + tn) * 100.0 / yTrue.length;
        double precYes = (tp + fp) == 0 ? 0.0 : tp / (double) (tp + fp);
        double recYes = (tp + fn) == 0 ? 0.0 : tp / (double) (tp + fn);
        double f1Yes = (precYes + recYes) == 0.0 ? 0.0 : 2.0 * precYes * recYes / (precYes + recYes);

        result.testAccuracy = acc;
        result.testPrecisionYes = precYes;
        result.testRecallYes = recYes;
        result.testF1Yes = f1Yes;
        result.testRocAuc = computeRocAuc(yTrue, yProb);
        result.testTp = tp;
        result.testFp = fp;
        result.testTn = tn;
        result.testFn = fn;
    }

    // Prints a single model's evaluation summary to stdout
    public static void printSingleResult(ModelResult r) {
        System.out.println("------------------------------------------------------------");
        System.out.printf(Locale.US, "Model: %s [%s]%n", r.modelName, r.stage);
        if (!r.notes.isEmpty()) {
            System.out.println("Notes: " + r.notes);
        }
        System.out.printf(Locale.US,
                "10-Fold CV -> Acc: %.2f%% | Prec(Yes): %.4f | Rec(Yes): %.4f | F1(Yes): %.4f | Wt-F1: %.4f | ROC-AUC: %.4f%n",
                r.cvAccuracy, r.cvPrecisionYes, r.cvRecallYes, r.cvF1Yes, r.cvWeightedF1, r.cvRocAuc);
        System.out.printf(Locale.US,
                "Holdout    -> Acc: %.2f%% | Prec(Yes): %.4f | Rec(Yes): %.4f | F1(Yes): %.4f | ROC-AUC: %.4f%n",
                r.testAccuracy, r.testPrecisionYes, r.testRecallYes, r.testF1Yes, r.testRocAuc);
        System.out.printf(Locale.US,
                "Confusion Matrix (CV): TN=%d, FP=%d, FN=%d, TP=%d | (Holdout): TN=%d, FP=%d, FN=%d, TP=%d%n",
                r.tn, r.fp, r.fn, r.tp, r.testTn, r.testFp, r.testFn, r.testTp);
        System.out.printf(Locale.US,
                "Runtime -> Train: %d ms | Predict(Test): %d ms | 10-Fold CV: %d ms%n",
                r.trainTimeMs, r.predictTimeMs, r.cvTimeMs);
        if (!r.binaryPath.isEmpty()) {
            System.out.println("Saved Binary: " + r.binaryPath);
        }
    }

    // Prints a formatted summary table for multiple models
    public static void printSummaryTable(List<ModelResult> results) {
        System.out.println("\n===========================================================================================================================");
        System.out.printf(Locale.US, "%-42s | %-8s | %-8s | %-8s | %-8s | %-7s | %-9s | %-9s%n",
                "Model", "CV Acc%", "Prec(Y)", "Rec(Y)", "F1(Y)", "ROC-AUC", "Train(ms)", "Pred(ms)");
        System.out.println("---------------------------------------------------------------------------------------------------------------------------");
        for (ModelResult r : results) {
            System.out.printf(Locale.US, "%-42s | %7.2f%% | %8.4f | %8.4f | %8.4f | %7.4f | %9d | %9d%n",
                    r.modelName, r.cvAccuracy, r.cvPrecisionYes, r.cvRecallYes,
                    r.cvF1Yes, r.cvRocAuc, r.trainTimeMs, r.predictTimeMs);
        }
        System.out.println("===========================================================================================================================\n");
    }

    // Exports a list of ModelResults to a CSV file
    public static void saveResultsCsv(List<ModelResult> results, String csvPath) throws Exception {
        File outFile = Paths.get(csvPath).toAbsolutePath().normalize().toFile();
        File parent = outFile.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(outFile.toPath(), StandardCharsets.UTF_8))) {
            pw.println("Model,Stage,CV_Accuracy_Pct,CV_Precision_Yes,CV_Recall_Yes,CV_F1_Yes,CV_Weighted_F1,CV_ROC_AUC,Test_Accuracy_Pct,Test_Precision_Yes,Test_Recall_Yes,Test_F1_Yes,Test_ROC_AUC,Train_Time_ms,Predict_Time_ms,CV_Time_ms,TN,FP,FN,TP,Test_TN,Test_FP,Test_FN,Test_TP,Binary_File,Notes");
            for (ModelResult r : results) {
                pw.printf(Locale.US,
                        "\"%s\",\"%s\",%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,\"%s\",\"%s\"%n",
                        r.modelName, r.stage,
                        r.cvAccuracy, r.cvPrecisionYes, r.cvRecallYes, r.cvF1Yes, r.cvWeightedF1, r.cvRocAuc,
                        r.testAccuracy, r.testPrecisionYes, r.testRecallYes, r.testF1Yes, r.testRocAuc,
                        r.trainTimeMs, r.predictTimeMs, r.cvTimeMs,
                        r.tn, r.fp, r.fn, r.tp,
                        r.testTn, r.testFp, r.testFn, r.testTp,
                        r.binaryPath.replace("\"", "'"),
                        r.notes.replace("\"", "'"));
            }
        }
    }

    // Exports dedicated Confusion Matrix CSV (both 10-Fold CV and Stratified Holdout) for all evaluated models
    public static void saveConfusionMatricesCsv(List<ModelResult> results, String csvPath) throws Exception {
        File outFile = Paths.get(csvPath).toAbsolutePath().normalize().toFile();
        File parent = outFile.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(outFile.toPath(), StandardCharsets.UTF_8))) {
            pw.println("Model,Stage,CV_TN,CV_FP,CV_FN,CV_TP,Holdout_TN,Holdout_FP,Holdout_FN,Holdout_TP");
            for (ModelResult r : results) {
                pw.printf(Locale.US, "\"%s\",\"%s\",%d,%d,%d,%d,%d,%d,%d,%d%n",
                        r.modelName, r.stage,
                        r.tn, r.fp, r.fn, r.tp,
                        r.testTn, r.testFp, r.testFn, r.testTp);
            }
        }
    }

    /**
     * Compares new leak-free/stratified evaluation results against a saved pre-fix
     * CSV file and exports a side-by-side Before vs. After comparison CSV.
     */
    public static void saveBeforeAfterComparisonCsv(
            List<ModelResult> afterResults, String beforeCsvPath, String outCsvPath) throws Exception {
        File beforeFile = Paths.get(beforeCsvPath).toAbsolutePath().normalize().toFile();
        if (!beforeFile.exists()) {
            return;
        }
        Map<String, double[]> beforeMap = new LinkedHashMap<>();
        try (BufferedReader br = Files.newBufferedReader(beforeFile.toPath(), StandardCharsets.UTF_8)) {
            String header = br.readLine();
            if (header == null) return;
            String line;
            while ((line = br.readLine()) != null) {
                if (line.trim().isEmpty()) continue;
                // Parse quoted model name + stage + numeric columns cleanly
                String[] tokens = splitCsvLine(line);
                if (tokens.length < 13) continue;
                String model = stripQuotes(tokens[0]);
                double[] vals = new double[]{
                        Double.parseDouble(tokens[2]),  // CV_Accuracy_Pct
                        Double.parseDouble(tokens[4]),  // CV_Recall_Yes
                        Double.parseDouble(tokens[5]),  // CV_F1_Yes
                        Double.parseDouble(tokens[7]),  // CV_ROC_AUC
                        Double.parseDouble(tokens[8]),  // Test_Accuracy_Pct
                        Double.parseDouble(tokens[12])  // Test_ROC_AUC
                };
                beforeMap.put(model, vals);
            }
        }

        File outFile = Paths.get(outCsvPath).toAbsolutePath().normalize().toFile();
        File parent = outFile.getParentFile();
        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
        System.out.println("\n================ BEFORE vs. AFTER FIX COMPARISON ================");
        System.out.printf(Locale.US, "%-36s | %-15s | %-15s | %-15s | %-15s%n",
                "Model", "CV F1 (B->A)", "CV AUC (B->A)", "Test Acc% (B->A)", "Test AUC (B->A)");
        System.out.println("------------------------------------------------------------------------------------------------------------");
        try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(outFile.toPath(), StandardCharsets.UTF_8))) {
            pw.println("Model,Before_CV_Acc,After_CV_Acc,Before_CV_Recall,After_CV_Recall,Before_CV_F1,After_CV_F1,Delta_CV_F1,Before_CV_AUC,After_CV_AUC,Delta_CV_AUC,Before_Test_Acc,After_Test_Acc,Before_Test_AUC,After_Test_AUC");
            for (ModelResult r : afterResults) {
                double[] b = beforeMap.get(r.modelName);
                if (b == null) continue;
                pw.printf(Locale.US,
                        "\"%s\",%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%+.6f,%.6f,%.6f,%+.6f,%.4f,%.4f,%.6f,%.6f%n",
                        r.modelName,
                        b[0], r.cvAccuracy,
                        b[1], r.cvRecallYes,
                        b[2], r.cvF1Yes, r.cvF1Yes - b[2],
                        b[3], r.cvRocAuc, r.cvRocAuc - b[3],
                        b[4], r.testAccuracy,
                        b[5], r.testRocAuc);
                System.out.printf(Locale.US, "%-36s | %.4f -> %.4f | %.4f -> %.4f | %5.2f -> %5.2f%% | %.4f -> %.4f%n",
                        r.modelName,
                        b[2], r.cvF1Yes,
                        b[3], r.cvRocAuc,
                        b[4], r.testAccuracy,
                        b[5], r.testRocAuc);
            }
        }
        System.out.println("============================================================================================================\n");
    }

    private static String stripQuotes(String s) {
        s = s.trim();
        if (s.length() >= 2 && s.startsWith("\"") && s.endsWith("\"")) {
            return s.substring(1, s.length() - 1);
        }
        return s;
    }

    private static String[] splitCsvLine(String line) {
        java.util.List<String> fields = new java.util.ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char c = line.charAt(i);
            if (c == '"') {
                inQuotes = !inQuotes;
                cur.append(c);
            } else if (c == ',' && !inQuotes) {
                fields.add(cur.toString());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        fields.add(cur.toString());
        return fields.toArray(new String[0]);
    }
}
