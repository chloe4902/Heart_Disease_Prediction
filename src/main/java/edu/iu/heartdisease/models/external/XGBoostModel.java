package edu.iu.heartdisease.models.external;

import edu.iu.heartdisease.utils.DataEncodingUtils;
import edu.iu.heartdisease.utils.DataEncodingUtils.FeatureEncoder;
import edu.iu.heartdisease.utils.ModelUtils;
import edu.iu.heartdisease.utils.ModelUtils.ModelResult;
import java.io.File;
import java.io.FileOutputStream;
import java.io.ObjectOutputStream;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;
import weka.core.Instances;

/**
 * External XGBoost classification model with strictly leak-free train-only and
 * in-fold imputation/encoding via {@link FeatureEncoder#fitOn(Instances)}.
 *
 * Uses official XGBoost4J native bindings (ml.dmlc:xgboost4j_2.12) and
 * automatically falls back to PureJavaXGBoostClassifier if native binaries are
 * unavailable on a target platform.
 */
public class XGBoostModel {

    private static Boolean nativeChecked = null;

    private static boolean isNativeXGBoostAvailable() {
        if (nativeChecked != null) {
            return nativeChecked;
        }
        try {
            DMatrix testMat = new DMatrix(new float[]{1.0f, 2.0f}, 1, 2, Float.NaN);
            testMat.dispose();
            nativeChecked = true;
        } catch (Throwable t) {
            System.out.println("[XGBoostModel] Native XGBoost4J binary unavailable on "
                    + System.getProperty("os.name") + "/" + System.getProperty("os.arch")
                    + " (" + t.getClass().getSimpleName() + "); using PureJavaXGBoostClassifier fallback.");
            nativeChecked = false;
        }
        return nativeChecked;
    }

    private static float[] toFloatLabels(int[] y) {
        float[] out = new float[y.length];
        for (int i = 0; i < y.length; i++) {
            out[i] = (float) y[i];
        }
        return out;
    }

    private static Booster trainNative(
            double[][] X, int[] y, int numRounds, double scalePosWeight) throws Exception {
        int n = X.length;
        int d = X[0].length;
        DMatrix dtrain = new DMatrix(DataEncodingUtils.flattenDoubleToFloat(X), n, d, Float.NaN);
        dtrain.setLabel(toFloatLabels(y));
        try {
            Map<String, Object> params = new HashMap<>();
            params.put("objective", "binary:logistic");
            params.put("eval_metric", "auc");
            params.put("eta", 0.05);
            params.put("max_depth", 5);
            params.put("lambda", 1.0);
            params.put("subsample", 0.8);
            params.put("colsample_bytree", 0.8);
            params.put("scale_pos_weight", scalePosWeight);
            params.put("seed", ModelUtils.RANDOM_SEED);
            params.put("verbosity", 0);
            Map<String, DMatrix> watches = new HashMap<>();
            return XGBoost.train(dtrain, params, numRounds, watches, null, null);
        } finally {
            dtrain.dispose();
        }
    }

    private static double[] predictNative(Booster booster, double[][] X) throws Exception {
        int n = X.length;
        int d = X[0].length;
        DMatrix dtest = new DMatrix(DataEncodingUtils.flattenDoubleToFloat(X), n, d, Float.NaN);
        try {
            float[][] raw = booster.predict(dtest);
            double[] probs = new double[n];
            for (int i = 0; i < n; i++) {
                probs[i] = raw[i][0];
            }
            return probs;
        } finally {
            dtest.dispose();
        }
    }

    private static ModelResult evaluateInternal(
            Instances cleanData,
            Instances trainData,
            Instances testData,
            String modelName,
            String stage,
            String binaryName,
            String modelDir,
            int numRounds,
            double scalePosWeight) throws Exception {

        boolean useNative = isNativeXGBoostAvailable();
        ModelResult result = new ModelResult(modelName, stage);

        // Fit encoder/imputer strictly on holdout trainData (zero test leakage)
        FeatureEncoder holdoutEncoder = FeatureEncoder.fitOn(trainData);
        double[][] XTrain = holdoutEncoder.encodeFeaturesDouble(trainData);
        int[] yTrain = holdoutEncoder.encodeLabels(trainData);
        double[][] XTest = holdoutEncoder.encodeFeaturesDouble(testData);
        int[] yTest = holdoutEncoder.encodeLabels(testData);

        int[] yAll = holdoutEncoder.encodeLabels(cleanData);
        int n = yAll.length;
        int[] foldOf = DataEncodingUtils.createStratifiedFolds(yAll, ModelUtils.NUM_FOLDS, ModelUtils.RANDOM_SEED);

        if (useNative) {
            result.notes = String.format(java.util.Locale.US,
                    "XGBoost4J native (rounds=%d, depth=5, eta=0.05, scale_pos_weight=%.1f) [in-fold imputation]",
                    numRounds, scalePosWeight);

            long tBuildStart = System.nanoTime();
            Booster holdoutBooster = trainNative(XTrain, yTrain, numRounds, scalePosWeight);
            long tBuildEnd = System.nanoTime();
            result.trainTimeMs = (tBuildEnd - tBuildStart) / 1_000_000L;

            try {
                if (binaryName != null && !binaryName.isEmpty()) {
                    File outDir = Paths.get(modelDir).toAbsolutePath().normalize().toFile();
                    if (!outDir.exists()) outDir.mkdirs();
                    File binFile = new File(outDir, binaryName);
                    holdoutBooster.saveModel(binFile.getAbsolutePath());
                    result.binaryPath = binFile.getPath();
                }

                long tPredStart = System.nanoTime();
                double[] testProbs = predictNative(holdoutBooster, XTest);
                int[] testPreds = new int[testProbs.length];
                for (int i = 0; i < testProbs.length; i++) {
                    testPreds[i] = testProbs[i] >= 0.50 ? 1 : 0;
                }
                long tPredEnd = System.nanoTime();
                result.predictTimeMs = (tPredEnd - tPredStart) / 1_000_000L;
                ModelUtils.populateTestMetrics(result, yTest, testPreds, testProbs);
            } finally {
                holdoutBooster.dispose();
            }

            // Leak-free Stratified 10-fold CV (fit encoder/imputer inside each training fold)
            double[] oofProbs = new double[n];
            int[] oofPreds = new int[n];
            long tCvStart = System.nanoTime();
            for (int fold = 0; fold < ModelUtils.NUM_FOLDS; fold++) {
                List<Integer> trList = new ArrayList<>();
                List<Integer> vaList = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    if (foldOf[i] == fold) vaList.add(i);
                    else trList.add(i);
                }
                int[] trIdx = trList.stream().mapToInt(Integer::intValue).toArray();
                int[] vaIdx = vaList.stream().mapToInt(Integer::intValue).toArray();

                Instances trFold = DataEncodingUtils.subsetInstances(cleanData, trIdx);
                Instances vaFold = DataEncodingUtils.subsetInstances(cleanData, vaIdx);

                FeatureEncoder foldEncoder = FeatureEncoder.fitOn(trFold);
                double[][] XTr = foldEncoder.encodeFeaturesDouble(trFold);
                int[] yTr = foldEncoder.encodeLabels(trFold);
                double[][] XVa = foldEncoder.encodeFeaturesDouble(vaFold);

                Booster foldBooster = trainNative(XTr, yTr, numRounds, scalePosWeight);
                try {
                    double[] foldProbs = predictNative(foldBooster, XVa);
                    for (int k = 0; k < vaIdx.length; k++) {
                        oofProbs[vaIdx[k]] = foldProbs[k];
                        oofPreds[vaIdx[k]] = foldProbs[k] >= 0.50 ? 1 : 0;
                    }
                } finally {
                    foldBooster.dispose();
                }
            }
            long tCvEnd = System.nanoTime();
            result.cvTimeMs = (tCvEnd - tCvStart) / 1_000_000L;
            ModelUtils.populateCvMetrics(result, yAll, oofPreds, oofProbs);
        } else {
            result.notes = String.format(java.util.Locale.US,
                    "PureJavaXGBoost fallback on %s/%s (rounds=%d, depth=5, eta=0.05, lambda=1.0, scale_pos_weight=%.1f) [in-fold imputation]",
                    System.getProperty("os.name"), System.getProperty("os.arch"), numRounds, scalePosWeight);

            PureJavaXGBoostClassifier holdoutModel = new PureJavaXGBoostClassifier(
                    numRounds, 5, 0.05, 1.0, 0.0, 1.0, 0.8, 0.8, scalePosWeight, ModelUtils.RANDOM_SEED);
            long tBuildStart = System.nanoTime();
            holdoutModel.fit(XTrain, yTrain);
            long tBuildEnd = System.nanoTime();
            result.trainTimeMs = (tBuildEnd - tBuildStart) / 1_000_000L;

            if (binaryName != null && !binaryName.isEmpty()) {
                File outDir = Paths.get(modelDir).toAbsolutePath().normalize().toFile();
                if (!outDir.exists()) outDir.mkdirs();
                File binFile = new File(outDir, binaryName);
                try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(binFile))) {
                    oos.writeObject(holdoutModel);
                }
                result.binaryPath = binFile.getPath();
            }

            long tPredStart = System.nanoTime();
            double[] testProbs = holdoutModel.predictProba(XTest);
            int[] testPreds = holdoutModel.predict(XTest, 0.50);
            long tPredEnd = System.nanoTime();
            result.predictTimeMs = (tPredEnd - tPredStart) / 1_000_000L;
            ModelUtils.populateTestMetrics(result, yTest, testPreds, testProbs);

            double[] oofProbs = new double[n];
            int[] oofPreds = new int[n];
            long tCvStart = System.nanoTime();
            for (int fold = 0; fold < ModelUtils.NUM_FOLDS; fold++) {
                List<Integer> trList = new ArrayList<>();
                List<Integer> vaList = new ArrayList<>();
                for (int i = 0; i < n; i++) {
                    if (foldOf[i] == fold) vaList.add(i);
                    else trList.add(i);
                }
                int[] trIdx = trList.stream().mapToInt(Integer::intValue).toArray();
                int[] vaIdx = vaList.stream().mapToInt(Integer::intValue).toArray();

                Instances trFold = DataEncodingUtils.subsetInstances(cleanData, trIdx);
                Instances vaFold = DataEncodingUtils.subsetInstances(cleanData, vaIdx);

                FeatureEncoder foldEncoder = FeatureEncoder.fitOn(trFold);
                double[][] XTr = foldEncoder.encodeFeaturesDouble(trFold);
                int[] yTr = foldEncoder.encodeLabels(trFold);
                double[][] XVa = foldEncoder.encodeFeaturesDouble(vaFold);

                PureJavaXGBoostClassifier foldModel = new PureJavaXGBoostClassifier(
                        numRounds, 5, 0.05, 1.0, 0.0, 1.0, 0.8, 0.8, scalePosWeight, ModelUtils.RANDOM_SEED + fold);
                foldModel.fit(XTr, yTr);
                double[] foldProbs = foldModel.predictProba(XVa);
                for (int k = 0; k < vaIdx.length; k++) {
                    oofProbs[vaIdx[k]] = foldProbs[k];
                    oofPreds[vaIdx[k]] = foldProbs[k] >= 0.50 ? 1 : 0;
                }
            }
            long tCvEnd = System.nanoTime();
            result.cvTimeMs = (tCvEnd - tCvStart) / 1_000_000L;
            ModelUtils.populateCvMetrics(result, yAll, oofPreds, oofProbs);
        }

        return result;
    }

    public static ModelResult run(Instances cleanData, Instances trainData, Instances testData, String modelDir)
            throws Exception {
        return evaluateInternal(
                cleanData, trainData, testData,
                "XGBoost",
                "Step2_External_Baseline",
                "XGBOOST",
                modelDir,
                80,
                1.0);
    }

    public static ModelResult runBalanced(Instances cleanData, Instances trainData, Instances testData, String modelDir)
            throws Exception {
        return evaluateInternal(
                cleanData, trainData, testData,
                "XGBoost (scale_pos_weight=4.0)",
                "Step3_External_Improved",
                "XGBOOST_BALANCED",
                modelDir,
                80,
                4.0);
    }

    public static void main(String[] args) throws Exception {
        String cleanPath = args.length > 0 ? args[0] : ModelUtils.DEFAULT_CLEAN_PATH;
        String trainPath = args.length > 1 ? args[1] : ModelUtils.DEFAULT_TRAIN_PATH;
        String testPath = args.length > 2 ? args[2] : ModelUtils.DEFAULT_TEST_PATH;
        String modelDir = args.length > 3 ? args[3] : ModelUtils.DEFAULT_MODEL_DIR;

        Instances cleanData = ModelUtils.loadArff(cleanPath);
        Instances trainData = ModelUtils.loadArff(trainPath);
        Instances testData = ModelUtils.loadArff(testPath);

        ModelResult baseline = run(cleanData, trainData, testData, modelDir);
        ModelUtils.printSingleResult(baseline);
    }
}
