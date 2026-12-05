package edu.iu.heartdisease.evaluation;
import edu.iu.heartdisease.models.external.XGBoostModel;
import edu.iu.heartdisease.models.weka.DecisionTreeModel;
import edu.iu.heartdisease.models.weka.RandomForestModel;
import edu.iu.heartdisease.utils.ModelUtils;
import edu.iu.heartdisease.utils.ModelUtils.ModelResult;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import weka.core.Instances;

/**
 * Step 2: Runs the 6 selected classification models (4 Weka + 2 external
 * gradient boosting models) on the processed ARFF datasets, saves serialized
 * binary model files, and exports evaluation metrics to CSV.
 *
 * Models: J48 (Decision Tree), RandomForest, LogisticRegression, NaiveBayes,
 * XGBoost, and LightGBM.
 */
public class Step2_BaselineModels {

    public static List<ModelResult> runAllBaselines(
            Instances cleanData, Instances trainData, Instances testData, String modelDir) throws Exception {

        List<ModelResult> results = new ArrayList<>();

        System.out.println("============================================================");
        System.out.println("STEP 2: 6 BASELINE CLASSIFICATION MODELS (4 WEKA + 2 EXTERNAL)");
        System.out.println("============================================================");

        // --- 4 Weka Algorithms ---
        ModelResult dt = DecisionTreeModel.run(cleanData, trainData, testData, modelDir);
        ModelUtils.printSingleResult(dt);
        results.add(dt);

        ModelResult rf = RandomForestModel.run(cleanData, trainData, testData, modelDir);
        ModelUtils.printSingleResult(rf);
        results.add(rf);

        //...

        // --- 2 External Boosting Algorithms ---
        ModelResult xgb = XGBoostModel.run(cleanData, trainData, testData, modelDir);
        ModelUtils.printSingleResult(xgb);
        results.add(xgb);

        //...

        return results;
    }

    public static void main(String[] args) throws Exception {
        String cleanPath = args.length > 0 ? args[0] : ModelUtils.DEFAULT_CLEAN_PATH;
        String trainPath = args.length > 1 ? args[1] : ModelUtils.DEFAULT_TRAIN_PATH;
        String testPath = args.length > 2 ? args[2] : ModelUtils.DEFAULT_TEST_PATH;
        String modelDir = args.length > 3 ? args[3] : ModelUtils.DEFAULT_MODEL_DIR;
        String csvOut = args.length > 4 ? args[4]
                : Paths.get("results", "java_eval", "step2_baseline_results.csv").toString();

        Instances cleanData = ModelUtils.loadArff(cleanPath);
        Instances trainData = ModelUtils.loadArff(trainPath);
        Instances testData = ModelUtils.loadArff(testPath);

        List<ModelResult> results = runAllBaselines(cleanData, trainData, testData, modelDir);
        ModelUtils.printSummaryTable(results);
        ModelUtils.saveResultsCsv(results, csvOut);
        System.out.println("Saved Step 2 results to: " + csvOut);
    }
}
