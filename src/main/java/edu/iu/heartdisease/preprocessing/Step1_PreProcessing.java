package edu.iu.heartdisease.preprocessing;
import java.io.File;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Locale;
import weka.core.Attribute;
import weka.core.AttributeStats;
import weka.core.Instances;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.supervised.instance.StratifiedRemoveFolds;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.instance.Randomize;
import weka.filters.unsupervised.instance.RemoveDuplicates;

public class Step1_PreProcessing {

    public static final int RANDOM_SEED = 42;

    public static void main(String[] args) throws Exception {
        String inputPath = (args.length > 0) ? args[0] : "data/raw/heart_disease.csv";
        String outputDirPath = (args.length > 1) ? args[1] : "data/processed";

        Path resolvedInput = Paths.get(inputPath).toAbsolutePath().normalize();
        Path resolvedOutDir = Paths.get(outputDirPath).toAbsolutePath().normalize();
        File inputFile = resolvedInput.toFile();
        File outDir = resolvedOutDir.toFile();
        outDir.mkdirs();

        if (!inputFile.exists() || !inputFile.isFile()) {
            throw new IllegalArgumentException("Input CSV file not found: " + resolvedInput);
        }

        // Load raw dataset
        CSVLoader loader = new CSVLoader();
        loader.setSource(inputFile);
        Instances rawData = loader.getDataSet();
        rawData.setClassIndex(rawData.numAttributes() - 1);

        System.out.println("=== STEP 1: RAW DATASET AUDIT & PRE-PROCESSING ===");
        System.out.println("Input file          : " + resolvedInput);
        System.out.println("Output directory    : " + resolvedOutDir);
        System.out.println("Number of instances : " + rawData.numInstances());
        System.out.println("Number of attributes: " + rawData.numAttributes());
        System.out.println("Target attribute    : " + rawData.classAttribute().name());

        // Verify target attribute has expected binary classes {No, Yes}
        int noIdx = rawData.classAttribute().indexOfValue("No");
        int yesIdx = rawData.classAttribute().indexOfValue("Yes");
        if (noIdx < 0 || yesIdx < 0) {
            throw new IllegalStateException("Expected binary target values {No, Yes}, found: "
                    + rawData.classAttribute());
        }

        printMissingAudit("RAW DATASET MISSING VALUES AUDIT", rawData);
        printClassDistribution("RAW CLASS DISTRIBUTION", rawData);

        // Explicitly audit Alcohol Consumption categories to verify "None" is not misread as missing
        Attribute alcoholAttr = rawData.attribute("Alcohol Consumption");
        if (alcoholAttr != null && alcoholAttr.isNominal()) {
            AttributeStats alcStats = rawData.attributeStats(alcoholAttr.index());
            System.out.println("\n--- Alcohol Consumption Category Audit ---");
            for (int v = 0; v < alcoholAttr.numValues(); v++) {
                int cnt = alcStats.nominalCounts[v];
                System.out.printf(Locale.US, "  Value %-10s: %5d (%.2f%%)%n",
                        alcoholAttr.value(v), cnt, (cnt * 100.0) / rawData.numInstances());
            }
            System.out.printf(Locale.US, "  True Missing (?): %5d (%.2f%%)  ['None' preserved as valid non-drinker level]%n",
                    alcStats.missingCount, (alcStats.missingCount * 100.0) / rawData.numInstances());
        }

        // Remove exact duplicate rows 
        RemoveDuplicates removeDup = new RemoveDuplicates();
        removeDup.setInputFormat(rawData);
        Instances cleanData = Filter.useFilter(rawData, removeDup);
        int removedDups = rawData.numInstances() - cleanData.numInstances();
        System.out.printf(Locale.US, "%nDuplicates removed  : %d (remaining: %d instances)%n",
                removedDups, cleanData.numInstances());

        // Shuffle full cleaned dataset deterministically to eliminate raw row-order sorting bias
        Randomize shuffleClean = new Randomize();
        shuffleClean.setRandomSeed(RANDOM_SEED);
        shuffleClean.setInputFormat(cleanData);
        cleanData = Filter.useFilter(cleanData, shuffleClean);

        File cleanFile = new File(outDir, "heart_disease_clean.arff");
        saveArff(cleanData, cleanFile.getAbsolutePath());

        // Stratified 80/20 Train/Test holdout split using StratifiedRemoveFolds (5 folds -> 80/20)
        StratifiedRemoveFolds trainSplit = new StratifiedRemoveFolds();
        trainSplit.setNumFolds(5);
        trainSplit.setFold(1);
        trainSplit.setSeed(RANDOM_SEED);
        trainSplit.setInvertSelection(true); // keep 4 of 5 folds = 80%
        trainSplit.setInputFormat(cleanData);
        Instances trainData = Filter.useFilter(cleanData, trainSplit);

        StratifiedRemoveFolds testSplit = new StratifiedRemoveFolds();
        testSplit.setNumFolds(5);
        testSplit.setFold(1);
        testSplit.setSeed(RANDOM_SEED);
        testSplit.setInvertSelection(false); // keep 1 of 5 folds = 20%
        testSplit.setInputFormat(cleanData);
        Instances testData = Filter.useFilter(cleanData, testSplit);

        // Shuffle within Train and Test splits so rows are not grouped by class
        Randomize shuffleTrain = new Randomize();
        shuffleTrain.setRandomSeed(RANDOM_SEED);
        shuffleTrain.setInputFormat(trainData);
        trainData = Filter.useFilter(trainData, shuffleTrain);

        Randomize shuffleTest = new Randomize();
        shuffleTest.setRandomSeed(RANDOM_SEED + 1);
        shuffleTest.setInputFormat(testData);
        testData = Filter.useFilter(testData, shuffleTest);

        File trainFile = new File(outDir, "heart_disease_train.arff");
        File testFile = new File(outDir, "heart_disease_test.arff");
        saveArff(trainData, trainFile.getAbsolutePath());
        saveArff(testData, testFile.getAbsolutePath());

        // Post-Preprocessing Verification Suite
        System.out.println("=== POST-PREPROCESSING VERIFICATION ===");
        if (trainData.numInstances() + testData.numInstances() != cleanData.numInstances()) {
            throw new IllegalStateException("Train + Test instance count mismatch!");
        }
        System.out.printf(Locale.US, "Split sizes verified: Clean=%d | Train=%d (%.1f%%) | Test=%d (%.1f%%)%n",
                cleanData.numInstances(),
                trainData.numInstances(), (trainData.numInstances() * 100.0) / cleanData.numInstances(),
                testData.numInstances(), (testData.numInstances() * 100.0) / cleanData.numInstances());

        printClassDistribution("STRATIFIED TRAIN CLASS DISTRIBUTION", trainData);
        printClassDistribution("STRATIFIED TEST CLASS DISTRIBUTION", testData);

        // Verify Train-only imputation produces 0 missing values on both Train and Test
        int trainMissingBefore = countTotalMissing(trainData);
        int testMissingBefore = countTotalMissing(testData);

        ReplaceMissingValues verifyImputer = new ReplaceMissingValues();
        verifyImputer.setInputFormat(trainData);
        Instances imputedTrain = Filter.useFilter(trainData, verifyImputer);
        Instances imputedTest = Filter.useFilter(testData, verifyImputer);

        int trainMissingAfter = countTotalMissing(imputedTrain);
        int testMissingAfter = countTotalMissing(imputedTest);

        System.out.printf(Locale.US,
                "%nTrain-Only Imputation Dry-Run Verification:%n"
                + "  Train missing cells: %d -> %d%n"
                + "  Test  missing cells: %d -> %d%n",
                trainMissingBefore, trainMissingAfter, testMissingBefore, testMissingAfter);

        if (trainMissingAfter != 0 || testMissingAfter != 0) {
            throw new IllegalStateException("Post-imputation verification failed: missing values remain!");
        }

        // Verify target has zero missing values across all splits
        if (cleanData.attributeStats(cleanData.classIndex()).missingCount != 0) {
            throw new IllegalStateException("Target attribute contains missing values!");
        }

        System.out.println("\nVERIFICATION PASSED: Stratified 80/20 split, target integrity, and");
        System.out.println("leakage-free train-only imputation confirmed.");
        System.out.println("Exported ARFF files (unimputed for in-fold CV & holdout pipelines):");
        System.out.println("  - " + cleanFile.getAbsolutePath());
        System.out.println("  - " + trainFile.getAbsolutePath());
        System.out.println("  - " + testFile.getAbsolutePath());
    }

    private static int countTotalMissing(Instances data) {
        int total = 0;
        for (int i = 0; i < data.numAttributes(); i++) {
            total += data.attributeStats(i).missingCount;
        }
        return total;
    }

    private static void printMissingAudit(String title, Instances data) {
        System.out.println("\n--- " + title + " ---");
        int totalMissing = 0;
        for (int i = 0; i < data.numAttributes(); i++) {
            AttributeStats stats = data.attributeStats(i);
            totalMissing += stats.missingCount;
            if (stats.missingCount > 0) {
                double pct = (stats.missingCount * 100.0) / data.numInstances();
                System.out.printf(Locale.US, "  Attribute %-25s: %4d missing (%.2f%%)%n",
                        data.attribute(i).name(), stats.missingCount, pct);
            }
        }
        int totalCells = data.numInstances() * (data.numAttributes() - 1);
        System.out.printf(Locale.US, "  Total missing predictor cells: %d / %d (%.3f%%)%n",
                totalMissing, totalCells, (totalMissing * 100.0) / totalCells);
    }

    private static void printClassDistribution(String title, Instances data) {
        System.out.println("\n--- " + title + " ---");
        AttributeStats classStats = data.attributeStats(data.classIndex());
        for (int i = 0; i < data.classAttribute().numValues(); i++) {
            String label = data.classAttribute().value(i);
            int count = classStats.nominalCounts[i];
            System.out.printf(Locale.US, "  Class %-10s: %5d (%.2f%%)%n",
                    label, count, (count * 100.0) / data.numInstances());
        }
    }

    private static void saveArff(Instances data, String filePath) throws Exception {
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(new File(filePath));
        saver.writeBatch();
    }
}
