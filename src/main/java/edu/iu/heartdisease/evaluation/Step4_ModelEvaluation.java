package edu.iu.heartdisease.evaluation;
import edu.iu.heartdisease.improvement.Step3_ModelImprovement;
import edu.iu.heartdisease.utils.ModelUtils;
import edu.iu.heartdisease.utils.ModelUtils.ModelResult;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import weka.core.Instances;

/**
 * Step 4: Full Model Evaluation Runner.
 * Executes Step 2 baselines and Step 3 improved models using 10-fold stratified
 * cross-validation (with strictly in-fold imputation) and stratified 80/20 holdout
 * evaluation, saves all binary model files, exports unified metrics and confusion
 * matrices CSVs, and generates a Before vs. After comparison table when pre-fix
 * results are present.
 */
public class Step4_ModelEvaluation {

    public static void main(String[] args) throws Exception {
        String cleanPath = args.length > 0 ? args[0] : ModelUtils.DEFAULT_CLEAN_PATH;
        String trainPath = args.length > 1 ? args[1] : ModelUtils.DEFAULT_TRAIN_PATH;
        String testPath = args.length > 2 ? args[2] : ModelUtils.DEFAULT_TEST_PATH;
        String modelDir = args.length > 3 ? args[3] : ModelUtils.DEFAULT_MODEL_DIR;
        String outDir = args.length > 4 ? args[4] : Paths.get("results", "java_eval").toString();

        System.out.println("Loading datasets...");
        System.out.println("  Clean ARFF : " + cleanPath);
        System.out.println("  Train ARFF : " + trainPath);
        System.out.println("  Test ARFF  : " + testPath);
        System.out.println("  Model Dir  : " + modelDir);

        Instances cleanData = ModelUtils.loadArff(cleanPath);
        Instances trainData = ModelUtils.loadArff(trainPath);
        Instances testData = ModelUtils.loadArff(testPath);

        List<ModelResult> step2Results = Step2_BaselineModels.runAllBaselines(
                cleanData, trainData, testData, modelDir);
        ModelUtils.saveResultsCsv(step2Results,
                Paths.get(outDir, "step2_baseline_results.csv").toString());

        List<ModelResult> step3Results = Step3_ModelImprovement.runAllImprovements(
                cleanData, trainData, testData, modelDir);
        ModelUtils.saveResultsCsv(step3Results,
                Paths.get(outDir, "step3_improvement_results.csv").toString());

        List<ModelResult> allResults = new ArrayList<>();
        allResults.addAll(step2Results);
        allResults.addAll(step3Results);
        ModelUtils.saveResultsCsv(allResults,
                Paths.get(outDir, "all_models_evaluation.csv").toString());
        ModelUtils.saveConfusionMatricesCsv(allResults,
                Paths.get(outDir, "confusion_matrices.csv").toString());

        // Compare against pre-fix snapshot if available
        ModelUtils.saveBeforeAfterComparisonCsv(
                allResults,
                Paths.get(outDir, "all_models_evaluation_before_fix.csv").toString(),
                Paths.get(outDir, "before_vs_after_comparison.csv").toString());

        System.out.println("\n================ FULL 10-FOLD CV COMPARISON TABLE ================");
        ModelUtils.printSummaryTable(allResults);

        ModelResult bestF1 = allResults.stream()
                .max(Comparator.comparingDouble(r -> r.cvF1Yes))
                .orElse(null);
        ModelResult bestAuc = allResults.stream()
                .max(Comparator.comparingDouble(r -> r.cvRocAuc))
                .orElse(null);
        ModelResult fastest = allResults.stream()
                .min(Comparator.comparingLong(r -> r.trainTimeMs + r.predictTimeMs))
                .orElse(null);

        System.out.println("=== KEY HIGHLIGHTS ===");
        if (bestF1 != null) {
            System.out.printf(Locale.US, "Best Minority-Class F1(Yes): %s (F1=%.4f, Recall=%.4f, Acc=%.2f%%)%n",
                    bestF1.modelName, bestF1.cvF1Yes, bestF1.cvRecallYes, bestF1.cvAccuracy);
        }
        if (bestAuc != null) {
            System.out.printf(Locale.US, "Best ROC-AUC               : %s (ROC-AUC=%.4f, F1=%.4f)%n",
                    bestAuc.modelName, bestAuc.cvRocAuc, bestAuc.cvF1Yes);
        }
        if (fastest != null) {
            System.out.printf(Locale.US, "Fastest Train+Predict      : %s (%d ms train, %d ms predict)%n",
                    fastest.modelName, fastest.trainTimeMs, fastest.predictTimeMs);
        }
        System.out.println("All evaluation CSVs exported to: " + outDir);
    }
}

