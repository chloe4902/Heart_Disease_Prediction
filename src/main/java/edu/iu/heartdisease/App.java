package edu.iu.heartdisease;

import edu.iu.heartdisease.evaluation.CrossValidationRunner;
import edu.iu.heartdisease.evaluation.CrossValidationRunner.Holdout;
import edu.iu.heartdisease.evaluation.CrossValidationRunner.Result;
import edu.iu.heartdisease.models.ModelFactory;
import edu.iu.heartdisease.preprocessing.DataAnalysis;
import edu.iu.heartdisease.preprocessing.DataPreparation;
import edu.iu.heartdisease.util.Csv;
import weka.classifiers.Classifier;
import weka.core.Instances;
import weka.core.Version;
import weka.core.converters.ConverterUtils.DataSource;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;


public class App {

    static final int FOLDS = 10;
    // Optional 3rd argument: comma-separated name fragments; only matching models (plus the "(reference)" baselines) are run
    private static String[] modelFilter = new String[0];
    static final double TEST_FRACTION = 0.20;

    // per model, one entry per seed: {CV acc, CV precision, CV recall, CV F1, CV AUC, CV MCC, test AUC, test F1}
    private static final String[] METRICS = {"CV_Accuracy", "CV_Precision", "CV_Recall", "CV_F1", "CV_AUC", "CV_MCC", "Test_AUC", "Test_F1"};

    private static Path resolveUserPath(String raw) {
        String cleaned = raw.trim();
        if ((cleaned.startsWith("\"") && cleaned.endsWith("\""))
                || (cleaned.startsWith("'") && cleaned.endsWith("'"))) {
            cleaned = cleaned.substring(1, cleaned.length() - 1).trim();
        }
        if (cleaned.startsWith("~/") || cleaned.startsWith("~\\")) {
            cleaned = System.getProperty("user.home") + cleaned.substring(1);
        }
        return Paths.get(cleaned).toAbsolutePath().normalize();
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        Path rawCsv = resolveUserPath(args.length > 0 && !args[0].isBlank()
                ? args[0]
                : Paths.get("data", "raw", "heart_disease.csv").toString());
        if (!Files.isRegularFile(rawCsv)) {
            throw new IllegalArgumentException(
                    "Input CSV file not found: " + rawCsv
                    + "\nPass a valid relative or absolute CSV path as the 1st argument.");
        }

        String[] seedArgs = (args.length > 1 && !args[1].isBlank() ? args[1] : "42").split(",");
        long[] seeds = new long[seedArgs.length];
        for (int i = 0; i < seeds.length; i++) seeds[i] = Long.parseLong(seedArgs[i].trim());

        String filterArg = args.length > 2 ? args[2].trim().toLowerCase(Locale.ROOT) : "";
        modelFilter = (filterArg.isEmpty() || filterArg.equals("all") || filterArg.equals("*"))
                ? new String[0]
                : filterArg.split(",");

        Path baseDir = (args.length > 3 && !args[3].isBlank())
                ? resolveUserPath(args[3])
                : Paths.get("").toAbsolutePath().normalize();

        System.out.println("==========================================================");
        System.out.println(" Heart Disease Prediction | Weka " + Version.VERSION + " | Java " + System.getProperty("java.version"));
        System.out.println(" Core Models: J48, RandomForest, Logistic, NaiveBayes, XGBoost, LightGBM");
        System.out.println(" Input CSV  : " + rawCsv);
        System.out.println(" Output Base: " + baseDir);
        System.out.println("==========================================================");

        Map<String, List<double[]>> aggregate = new LinkedHashMap<>();
        for (int i = 0; i < seeds.length; i++) {
            runSeed(rawCsv, baseDir, seeds[i], i == 0, aggregate);
        }

        if (seeds.length > 1) {
            writeAggregate(aggregate, baseDir.resolve(Paths.get("results", "java", "summary_across_seeds.csv")));
        }
        System.out.println("\nAll done.");
    }

    private static void runSeed(Path rawCsv, Path baseDir, long seed, boolean exportTopLevelBinaries,
                                Map<String, List<double[]>> aggregate) throws Exception {
        Path processed = baseDir.resolve(Paths.get("data", "processed", "seed_" + seed));
        Path out = baseDir.resolve(Paths.get("results", "java", "seed_" + seed));
        Path modelDir = baseDir.resolve(Paths.get("saved_models", "seed_" + seed));
        Path topModelDir = exportTopLevelBinaries ? baseDir.resolve("saved_models") : null;
        System.out.println("\n\n################ SEED " + seed + " ################");

        // === STEP 1: PRE-PROCESSING ===
        System.out.println("\n### STEP 1 - PRE-PROCESSING");
        // Preserve "None" in Alcohol Consumption as valid non-drinker category; only 32 true blanks become '?'
        Instances raw = DataPreparation.loadRaw(rawCsv, false);
        System.out.printf("Loaded %d rows x %d attributes, class = %s%n",
                raw.numInstances(), raw.numAttributes(), raw.classAttribute().name());

        // 1a. data analysis
        DataAnalysis.rowOrderAudit(raw, 10, out.resolve("01_row_order_audit.csv"));
        DataAnalysis.missingReport(raw, out.resolve("02_missing_values.csv"));
        DataAnalysis.numericSummary(raw, out.resolve("03_numeric_summary.csv"));
        DataAnalysis.targetAssociation(raw, out.resolve("04_target_association.csv"));

        // 1b. split FIRST (shuffled + stratified), impute AFTER, fit on train only
        Instances[] split = DataPreparation.stratifiedSplit(raw, TEST_FRACTION, seed);
        Instances train = split[0], test = split[1];
        System.out.printf("Stratified split: train=%d, test=%d%n", train.numInstances(), test.numInstances());
        DataAnalysis.verifySplit(raw, train, test, out.resolve("05_verify_split.csv"));
        DataAnalysis.rowOrderAudit(train, 10, out.resolve("06_row_order_after_shuffle_train.csv"));

        Instances[] clean = DataPreparation.imputeFitOnTrain(train, test);
        DataAnalysis.verifyImputation(train, clean[0], test, clean[1], out.resolve("07_verify_imputation.csv"));
        DataAnalysis.verifyTrainTestDistribution(clean[0], clean[1], out.resolve("08_verify_train_test_distribution.csv"));

        // 1c. ARFF output. *_raw keeps missing values (CV imputes inside each fold); *_clean is train-imputed
        DataPreparation.saveArff(train, processed.resolve("heart_train_raw.arff"));
        DataPreparation.saveArff(test, processed.resolve("heart_test_raw.arff"));
        DataPreparation.saveArff(clean[0], processed.resolve("heart_train_clean.arff"));
        DataPreparation.saveArff(clean[1], processed.resolve("heart_test_clean.arff"));
        System.out.println("ARFF files written to " + processed);

        // === STEPS 2-4: MODELS + EVALUATION ===
        Instances trainArff = DataSource.read(processed.resolve("heart_train_raw.arff").toAbsolutePath().toString());
        Instances testArff = DataSource.read(processed.resolve("heart_test_raw.arff").toAbsolutePath().toString());
        trainArff.setClassIndex(trainArff.attribute(DataPreparation.TARGET).index());
        testArff.setClassIndex(testArff.attribute(DataPreparation.TARGET).index());
        int yes = DataPreparation.positiveIndex(trainArff);

        try (Csv csv = new Csv(out.resolve("09_model_results.csv"),
                "Step", "Model", "CV_Accuracy", "CV_Precision", "CV_Recall", "CV_F1", "CV_AUC", "CV_MCC",
                "CV_Train_ms_per_fold", "CV_Predict_ms_per_fold",
                "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1", "Test_AUC", "Test_MCC",
                "Test_Train_ms", "Test_Predict_ms", "Test_TN", "Test_FP", "Test_FN", "Test_TP")) {

            System.out.println("\n### STEP 2 - 2 REFERENCES + 6 CORE BASELINE MODELS (4 Weka + XGBoost + LightGBM)");
            runAll("Step2", ModelFactory.step2(seed, yes), trainArff, testArff, seed, yes,
                    modelDir, topModelDir, csv, aggregate);

            System.out.println("\n### STEP 3 - 12 IMPROVEMENT PIPELINES (Imbalance / Resampling / K-Means / InfoGain / PCA / Nested CV / Voting)");
            runAll("Step3", ModelFactory.step3(seed, yes), trainArff, testArff, seed, yes,
                    modelDir, topModelDir, csv, aggregate);
        }
        System.out.println("\nSeed " + seed + " done. Tables in " + out + ", ARFF in " + processed + ", binaries in " + modelDir);
    }

    private static void runAll(String step, Map<String, Classifier> models, Instances train, Instances test,
                               long seed, int yes, Path modelDir, Path topModelDir,
                               Csv csv, Map<String, List<double[]>> aggregate) throws Exception {
        System.out.printf("%-42s %-15s %-15s %-15s %-15s %s%n",
                "Model", "F1(Yes)", "Recall(Yes)", "AUC", "MCC", "train/pred ms per fold");
        for (var e : models.entrySet()) {
            if (!selected(e.getKey())) continue;
            Result r = CrossValidationRunner.crossValidate(e.getKey(), e.getValue(), train, FOLDS, seed, yes);
            Holdout h = CrossValidationRunner.holdout(e.getValue(), train, test, yes);

            String binName = toBinaryName(e.getKey());
            if (binName != null) {
                CrossValidationRunner.saveBinaryModel(h.trainedModel(), modelDir.resolve(binName));
                if (topModelDir != null) {
                    CrossValidationRunner.saveBinaryModel(h.trainedModel(), topModelDir.resolve(binName));
                }
            }

            System.out.printf(Locale.ROOT, "%-42s %-15s %-15s %-15s %-15s %.0f / %.0f%n",
                    r.name(), r.f1(), r.recall(), r.auc(), r.mcc(),
                    r.trainMsPerFold(), r.predictMsPerFold());
            csv.row(step, r.name(), r.accuracy(), r.precision(), r.recall(), r.f1(), r.auc(), r.mcc(),
                    r.trainMsPerFold(), r.predictMsPerFold(),
                    h.accuracy(), h.precision(), h.recall(), h.f1(), h.auc(), h.mcc(), h.trainMs(), h.predictMs(),
                    (int) h.confusion()[1 - yes][1 - yes], (int) h.confusion()[1 - yes][yes],
                    (int) h.confusion()[yes][1 - yes], (int) h.confusion()[yes][yes]);
            aggregate.computeIfAbsent(r.name(), k -> new ArrayList<>()).add(new double[] {
                    r.accuracy().mean(), r.precision().mean(), r.recall().mean(), r.f1().mean(), r.auc().mean(),
                    r.mcc().mean(), h.auc(), h.f1()});
        }
    }

    // Maps each model to a clean assignment-style binary filename (e.g., DECISIONTREE)
    private static String toBinaryName(String modelName) {
        if (modelName.contains("(reference)")) return null;
        return switch (modelName) {
            case "Decision Tree (J48)" -> "DECISIONTREE";
            case "Random Forest" -> "RANDOMFOREST";
            case "Logistic Regression" -> "LOGISTICREGRESSION";
            case "Naive Bayes" -> "NAIVEBAYES";
            case "XGBoost" -> "XGBOOST";
            case "LightGBM" -> "LIGHTGBM";
            case "J48 (Cost-Sens 4:1 + Nested CV Tuned)" -> "DECISIONTREE_IMPROVED";
            case "Random Forest (Cost-Sens 4:1 + Tuned)" -> "RANDOMFOREST_IMPROVED";
            case "Logistic Regression (Cost-Sens 4:1)" -> "LOGISTICREGRESSION_IMPROVED";
            case "Naive Bayes (Cost-Sens 4:1)" -> "NAIVEBAYES_IMPROVED";
            case "XGBoost (scale_pos_weight=4.0)" -> "XGBOOST_BALANCED";
            case "LightGBM (is_unbalance=true)" -> "LIGHTGBM_BALANCED";
            case "ClassBalancer + Random Forest" -> "CLASSBALANCER_RF";
            case "SpreadSubsample (1:1) + Logistic" -> "SUBSAMPLE_LR";
            case "K-Means (k=4) + Cost-Sens RF" -> "KMEANS_RF";
            case "InfoGain Top-10 FS + Cost-Sens RF" -> "INFOGAIN_RF";
            case "PCA (95% var) + Cost-Sens Logistic" -> "PCA_LR";
            case "Voting Ensemble (Cost-Sens RF+LR+NB)" -> "ENSEMBLE_VOTING";
            default -> modelName.toUpperCase().replaceAll("[^A-Z0-9]+", "_").replaceAll("^_|_$", "");
        };
    }

    private static boolean selected(String modelName) {
        if (modelFilter.length == 0 || modelName.contains("(reference)")) return true;
        String n = modelName.toLowerCase();
        for (String f : modelFilter) if (!f.isBlank() && n.contains(f.trim())) return true;
        return false;
    }

    // Mean and standard deviation of every metric over the seeds
    private static void writeAggregate(Map<String, List<double[]>> aggregate, Path file) throws Exception {
        List<String> header = new ArrayList<>();
        header.add("Model");
        header.add("Seeds");
        for (String m : METRICS) { header.add(m + "_mean"); header.add(m + "_std"); }
        System.out.println("\n### SUMMARY ACROSS SEEDS (mean ± std over seeds of the per-seed CV means)");
        System.out.printf("%-42s %-17s %-17s %-17s%n", "Model", "CV_F1", "CV_AUC", "Test_AUC");
        try (Csv csv = new Csv(file, header.toArray(new String[0]))) {
            for (var e : aggregate.entrySet()) {
                List<double[]> runs = e.getValue();
                List<Object> row = new ArrayList<>();
                row.add(e.getKey());
                row.add(runs.size());
                double[] means = new double[METRICS.length], stds = new double[METRICS.length];
                for (int m = 0; m < METRICS.length; m++) {
                    double sum = 0;
                    for (double[] r : runs) sum += r[m];
                    means[m] = sum / runs.size();
                    double ss = 0;
                    for (double[] r : runs) ss += (r[m] - means[m]) * (r[m] - means[m]);
                    stds[m] = runs.size() > 1 ? Math.sqrt(ss / (runs.size() - 1)) : 0;
                    row.add(means[m]);
                    row.add(stds[m]);
                }
                csv.row(row.toArray());
                System.out.printf(Locale.ROOT, "%-42s %.4f±%.4f   %.4f±%.4f   %.4f±%.4f%n", e.getKey(),
                        means[3], stds[3], means[4], stds[4], means[6], stds[6]);
            }
        }
        System.out.println("Written: " + file);
    }
}
