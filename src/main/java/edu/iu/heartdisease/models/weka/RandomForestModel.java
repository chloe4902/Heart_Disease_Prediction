package edu.iu.heartdisease.models.weka;

import edu.iu.heartdisease.utils.ModelUtils;
import edu.iu.heartdisease.utils.ModelUtils.ModelResult;
import weka.classifiers.Classifier;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;

public class RandomForestModel {

    public static Classifier createClassifier() {
        RandomForest rf = new RandomForest();
        rf.setNumIterations(100);
        rf.setSeed(ModelUtils.RANDOM_SEED);
        rf.setNumExecutionSlots(0); // use available CPU cores
        return rf;
    }

    public static ModelResult run(Instances cleanData, Instances trainData, Instances testData, String modelDir)
            throws Exception {
        return ModelUtils.evaluateWekaModel(
                createClassifier(),
                cleanData,
                trainData,
                testData,
                "Random Forest",
                "Step2_Weka_Baseline",
                "RANDOMFOREST",
                modelDir,
                "Weka RandomForest with 100 trees, seed=42");
    }

    public static void main(String[] args) throws Exception {
        String cleanPath = args.length > 0 ? args[0] : ModelUtils.DEFAULT_CLEAN_PATH;
        String trainPath = args.length > 1 ? args[1] : ModelUtils.DEFAULT_TRAIN_PATH;
        String testPath = args.length > 2 ? args[2] : ModelUtils.DEFAULT_TEST_PATH;
        String modelDir = args.length > 3 ? args[3] : ModelUtils.DEFAULT_MODEL_DIR;

        Instances cleanData = ModelUtils.loadArff(cleanPath);
        Instances trainData = ModelUtils.loadArff(trainPath);
        Instances testData = ModelUtils.loadArff(testPath);

        ModelResult result = run(cleanData, trainData, testData, modelDir);
        ModelUtils.printSingleResult(result);
    }
}
