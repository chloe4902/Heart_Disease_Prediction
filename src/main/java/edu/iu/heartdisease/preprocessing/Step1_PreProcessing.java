package edu.iu.heartdisease.preprocessing;
import java.io.File;
import weka.core.AttributeStats;
import weka.core.Instances;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.instance.Randomize;
import weka.filters.unsupervised.instance.RemoveDuplicates;
import weka.filters.unsupervised.instance.RemovePercentage;

public class Step1_PreProcessing {
    public static void main(String[] args) throws Exception {

        String inputPath = (args.length > 0) ? args[0] : "data/raw/heart_disease.csv";
        String outputDir = (args.length > 1) ? args[1] : "data/processed";
        new File(outputDir).mkdirs();

        File inputFile = new File(inputPath);
        if (!inputFile.exists()) {
            System.out.println("File not found: " + inputFile.getAbsolutePath());
            return;
        }

        //Load raw dataset
        CSVLoader loader = new CSVLoader();
        loader.setSource(inputFile);
        Instances rawData = loader.getDataSet();

        // Set Heart Disease Status as target class label
        rawData.setClassIndex(rawData.numAttributes() - 1);

        System.out.println("=== RAW DATASET ANALYSIS ===");
        System.out.println("Number of instances: " + rawData.numInstances());
        System.out.println("Number of attributes: " + rawData.numAttributes());
        System.out.println("Target label: " + rawData.classAttribute().name());

        System.out.println("\n--- Missing Values Check ---");
        for (int i = 0; i < rawData.numAttributes(); i++) {
            AttributeStats stats = rawData.attributeStats(i);
            if (stats.missingCount > 0) {
                double pct = (stats.missingCount * 100.0) / rawData.numInstances();
                System.out.printf("Attribute %-25s: %d missing (%.2f%%)\n",
                        rawData.attribute(i).name(), stats.missingCount, pct);
            }
        }

        System.out.println("\n--- Class Distribution ---");
        AttributeStats classStats = rawData.attributeStats(rawData.classIndex());
        for (int i = 0; i < rawData.classAttribute().numValues(); i++) {
            String label = rawData.classAttribute().value(i);
            int count = classStats.nominalCounts[i];
            System.out.printf("Class %-10s: %d (%.2f%%)\n",
                    label, count, (count * 100.0) / rawData.numInstances());
        }

        // Remove duplicate instances
        RemoveDuplicates removeDup = new RemoveDuplicates();
        removeDup.setInputFormat(rawData);
        Instances cleanData = Filter.useFilter(rawData, removeDup);

        // Impute missing values (Mean for numeric, Mode for nominal)
        ReplaceMissingValues replaceMissing = new ReplaceMissingValues();
        replaceMissing.setInputFormat(cleanData);
        cleanData = Filter.useFilter(cleanData, replaceMissing);

        System.out.println("\n=== AFTER CLEANING ===");
        System.out.println("Remaining instances: " + cleanData.numInstances());

        saveArff(cleanData, outputDir + File.separator + "heart_disease_clean.arff");

        // Shuffle dataset before splitting
        Randomize randomize = new Randomize();
        randomize.setRandomSeed(42);
        randomize.setInputFormat(cleanData);
        Instances shuffledData = Filter.useFilter(cleanData, randomize);

        // Create Train set (remove 20% -> keep 80%)
        RemovePercentage trainFilter = new RemovePercentage();
        trainFilter.setPercentage(20);
        trainFilter.setInvertSelection(false);
        trainFilter.setInputFormat(shuffledData);
        Instances trainData = Filter.useFilter(shuffledData, trainFilter);

        // Create Test set (keep only 20%)
        RemovePercentage testFilter = new RemovePercentage();
        testFilter.setPercentage(20);
        testFilter.setInvertSelection(true);
        testFilter.setInputFormat(shuffledData);
        Instances testData = Filter.useFilter(shuffledData, testFilter);

        saveArff(trainData, outputDir + File.separator + "heart_disease_train.arff");
        saveArff(testData, outputDir + File.separator + "heart_disease_test.arff");

        System.out.println("Successfully exported 3 ARFF files to: " + outputDir);
        System.out.println("Train set: " + trainData.numInstances() + " instances | Test set: " + testData.numInstances() + " instances");
    }

    private static void saveArff(Instances data, String filePath) throws Exception {
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(new File(filePath));
        saver.writeBatch();
    }
}
