package edu.iu.heartdisease.preprocessing;

import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.instance.RemoveDuplicates;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * For 10-fold CV, models read the UNIMPUTED heart_train_raw.arff so imputation is
 * fitted strictly inside each training fold via FilteredClassifier.
 */
public final class DataPreparation {

    public static final String TARGET = "Heart Disease Status";
    public static final String POSITIVE = "Yes";
    private static final String ALCOHOL = "Alcohol Consumption";

    private DataPreparation() {}

    /**
     * Loads the raw CSV, converts empty cells to Weka missing ('?'), preserves
     * literal "None" in Alcohol Consumption as a valid nominal level, and removes
     * exact duplicate rows via Weka's RemoveDuplicates filter.
     */
    public static Instances loadRaw(Path csv, boolean recodeBlankAlcoholAsCategory) throws Exception {
        List<String> lines = Files.readAllLines(csv, StandardCharsets.UTF_8);
        String[] header = lines.get(0).replace("\uFEFF", "").split(",", -1);
        int alcoholIdx = Arrays.asList(header).indexOf(ALCOHOL);

        List<String> cleaned = new ArrayList<>();
        cleaned.add(String.join(",", header));
        for (int r = 1; r < lines.size(); r++) {
            String line = lines.get(r);
            if (line.isBlank()) continue;
            String[] f = line.split(",", -1);
            if (f.length != header.length)
                throw new IOException("Row " + r + " has " + f.length + " fields, expected " + header.length);
            for (int i = 0; i < f.length; i++) {
                String v = f[i].trim();
                if (v.isEmpty()) v = (recodeBlankAlcoholAsCategory && i == alcoholIdx) ? "Unreported" : "?";
                f[i] = v;
            }
            cleaned.add(String.join(",", f));
        }

        File tmp = File.createTempFile("heart_clean_", ".csv");
        try {
            Files.write(tmp.toPath(), cleaned, StandardCharsets.UTF_8);
            CSVLoader loader = new CSVLoader();
            loader.setSource(tmp);
            Instances data = loader.getDataSet();
            data.setClassIndex(data.attribute(TARGET).index());
            for (int a = 0; a < data.numAttributes(); a++) {
                if (!data.attribute(a).isNumeric() && !data.attribute(a).isNominal())
                    throw new IllegalStateException("Unexpected attribute type for " + data.attribute(a).name());
            }

            // Explicit duplicate removal check (Step 1 Data Cleaning requirement)
            int beforeDup = data.numInstances();
            RemoveDuplicates removeDup = new RemoveDuplicates();
            removeDup.setInputFormat(data);
            data = Filter.useFilter(data, removeDup);
            System.out.printf("Duplicate check: removed %d exact duplicate rows (remaining: %d)%n",
                    beforeDup - data.numInstances(), data.numInstances());

            return data;
        } finally {
            tmp.delete();
        }
    }

    // Index of the "Yes" (positive) class value
    public static int positiveIndex(Instances data) {
        int idx = data.classAttribute().indexOfValue(POSITIVE);
        if (idx < 0) throw new IllegalStateException("Class value '" + POSITIVE + "' not found");
        return idx;
    }

    /**
     * Shuffled, stratified hold-out split: every class is split separately with the same test fraction,
     * so class proportions in train and test equal the full-data proportions (exact 80/20).
     * @return {train, test}
     */
    public static Instances[] stratifiedSplit(Instances data, double testFraction, long seed) {
        Random rnd = new Random(seed);
        Instances shuffled = new Instances(data);
        shuffled.randomize(rnd); // essential: the raw file is sorted by class

        Instances train = new Instances(data, 0);
        Instances test = new Instances(data, 0);
        for (int c = 0; c < data.numClasses(); c++) {
            List<Instance> group = new ArrayList<>();
            for (Instance inst : shuffled) if ((int) inst.classValue() == c) group.add(inst);
            int nTest = (int) Math.round(group.size() * testFraction);
            for (int i = 0; i < group.size(); i++) (i < nTest ? test : train).add(group.get(i));
        }
        train.randomize(rnd);
        test.randomize(rnd);
        return new Instances[] {train, test};
    }

    /**
     * Fits mean/mode imputation on TRAIN only and applies it to both parts.
     * @return {trainImputed, testImputed}
     */
    public static Instances[] imputeFitOnTrain(Instances train, Instances test) throws Exception {
        ReplaceMissingValues imputer = new ReplaceMissingValues();
        imputer.setInputFormat(train);
        Instances trainImp = Filter.useFilter(train, imputer);
        Instances testImp = Filter.useFilter(test, imputer); // reuses statistics learned from train only
        return new Instances[] {trainImp, testImp};
    }

    public static void saveArff(Instances data, Path file) throws IOException {
        if (file.getParent() != null) Files.createDirectories(file.getParent());
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(file.toFile());
        saver.writeBatch();
    }
}
