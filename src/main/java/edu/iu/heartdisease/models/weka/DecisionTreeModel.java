package edu.iu.heartdisease.models.weka;
import edu.iu.heartdisease.utils.ModelUtils;
import edu.iu.heartdisease.utils.ModelUtils.ModelResult;
import weka.classifiers.Classifier;
import weka.classifiers.trees.J48;
import weka.core.Instances;

/**
 * Weka Decision Tree (J48 / C4.5) classification model for Heart Disease Prediction.
 * Can be executed standalone or invoked from the main evaluation pipeline.
 */

public class DecisionTreeModel {

    public static Classifier createClassifier() {
        J48 j48 = new J48();
        j48.setConfidenceFactor(0.25f);
        j48.setMinNumObj(2);
        return j48;
    }

    public static ModelResult run(Instances cleanData, Instances trainData, Instances testData, String modelDir)
            throws Exception {
        return ModelUtils.evaluateWekaModel(
                createClassifier(),
                cleanData,
                trainData,
                testData,
                "Decision Tree (J48)",
                "Step2_Weka_Baseline",
                "DECISIONTREE",
                modelDir,
                "Weka J48 (C4.5) with default pruning C=0.25, M=2");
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
