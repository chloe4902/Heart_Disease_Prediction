package edu.iu.heartdisease.models;

import edu.iu.heartdisease.preprocessing.DataPreparation;
import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;
import weka.classifiers.AbstractClassifier;
import weka.core.Attribute;
import weka.core.Capabilities;
import weka.core.Instance;
import weka.core.Instances;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Weka-compatible XGBoost classifier ({@link AbstractClassifier}) so XGBoost plugs
 * directly into {@link ModelFactory}, {@code FilteredClassifier} (for in-fold
 * imputation), {@code CrossValidationRunner} (identical 10-fold CV + multi-seed
 * summary), and Weka binary serialization ({@code SerializationHelper}).
 *
 * Uses official XGBoost4J native bindings when available and automatically falls
 * back to {@link PureJavaXGBoostClassifier} on platforms without native binaries.
 */
public class XGBoostWekaClassifier extends AbstractClassifier {

    private static final long serialVersionUID = 1L;
    private static volatile Boolean nativeAvailable = null;

    private final int numRounds;
    private final int maxDepth;
    private final double learningRate;
    private final double regLambda;
    private final double subsample;
    private final double colsampleBytree;
    private final double scalePosWeight;
    private final int seed;

    // Learned schema/encoding metadata (fitted strictly inside buildClassifier on training data)
    private int numInputAttrs;
    private int classIdx;
    private int positiveClassIdx;
    private boolean[] isNominal;
    private int[] nominalCard;
    private int numEncodedCols;
    private boolean usedNative;

    // Serializable model representations
    private byte[] nativeModelBytes;
    private transient Booster cachedBooster;
    private PureJavaXGBoostClassifier fallbackModel;

    public XGBoostWekaClassifier(int numRounds, int maxDepth, double learningRate,
                                 double scalePosWeight, int seed) {
        this.numRounds = numRounds;
        this.maxDepth = maxDepth;
        this.learningRate = learningRate;
        this.regLambda = 1.0;
        this.subsample = 0.8;
        this.colsampleBytree = 0.8;
        this.scalePosWeight = scalePosWeight;
        this.seed = seed;
    }

    private static boolean checkNativeAvailable() {
        if (nativeAvailable != null) return nativeAvailable;
        synchronized (XGBoostWekaClassifier.class) {
            if (nativeAvailable != null) return nativeAvailable;
            try {
                DMatrix probe = new DMatrix(new float[]{1.0f, 2.0f}, 1, 2, Float.NaN);
                probe.dispose();
                nativeAvailable = true;
            } catch (Throwable t) {
                System.out.println("[XGBoostWekaClassifier] Native XGBoost4J unavailable on "
                        + System.getProperty("os.name") + "/" + System.getProperty("os.arch")
                        + " (" + t.getClass().getSimpleName() + "); using PureJavaXGBoostClassifier fallback.");
                nativeAvailable = false;
            }
            return nativeAvailable;
        }
    }

    @Override
    public Capabilities getCapabilities() {
        Capabilities cap = super.getCapabilities();
        cap.disableAll();
        cap.enable(Capabilities.Capability.NUMERIC_ATTRIBUTES);
        cap.enable(Capabilities.Capability.NOMINAL_ATTRIBUTES);
        cap.enable(Capabilities.Capability.MISSING_VALUES);
        cap.enable(Capabilities.Capability.BINARY_CLASS);
        return cap;
    }

    @Override
    public void buildClassifier(Instances data) throws Exception {
        getCapabilities().testWithFail(data);

        // Dispose any previous native handle
        if (cachedBooster != null) {
            cachedBooster.dispose();
            cachedBooster = null;
        }
        nativeModelBytes = null;
        fallbackModel = null;

        this.numInputAttrs = data.numAttributes();
        this.classIdx = data.classIndex();
        this.positiveClassIdx = DataPreparation.positiveIndex(data);
        this.isNominal = new boolean[numInputAttrs];
        this.nominalCard = new int[numInputAttrs];

        int cols = 0;
        for (int a = 0; a < numInputAttrs; a++) {
            if (a == classIdx) continue;
            Attribute att = data.attribute(a);
            if (att.isNominal()) {
                isNominal[a] = true;
                nominalCard[a] = att.numValues();
                cols += att.numValues();
            } else {
                isNominal[a] = false;
                nominalCard[a] = 1;
                cols += 1;
            }
        }
        this.numEncodedCols = cols;

        int n = data.numInstances();
        this.usedNative = checkNativeAvailable();

        if (usedNative) {
            float[] flat = new float[n * numEncodedCols];
            float[] labels = new float[n];
            for (int r = 0; r < n; r++) {
                Instance inst = data.instance(r);
                encodeRowFloat(inst, flat, r * numEncodedCols);
                labels[r] = ((int) inst.classValue() == positiveClassIdx) ? 1.0f : 0.0f;
            }
            DMatrix dtrain = new DMatrix(flat, n, numEncodedCols, Float.NaN);
            dtrain.setLabel(labels);
            try {
                Map<String, Object> params = new HashMap<>();
                params.put("objective", "binary:logistic");
                params.put("eval_metric", "auc");
                params.put("eta", learningRate);
                params.put("max_depth", maxDepth);
                params.put("lambda", regLambda);
                params.put("subsample", subsample);
                params.put("colsample_bytree", colsampleBytree);
                params.put("scale_pos_weight", scalePosWeight);
                params.put("seed", seed);
                params.put("verbosity", 0);
                cachedBooster = XGBoost.train(dtrain, params, numRounds, new HashMap<>(), null, null);
                nativeModelBytes = cachedBooster.toByteArray();
            } finally {
                dtrain.dispose();
            }
        } else {
            double[][] X = new double[n][numEncodedCols];
            int[] y = new int[n];
            for (int r = 0; r < n; r++) {
                Instance inst = data.instance(r);
                encodeRowDouble(inst, X[r]);
                y[r] = ((int) inst.classValue() == positiveClassIdx) ? 1 : 0;
            }
            fallbackModel = new PureJavaXGBoostClassifier(
                    numRounds, maxDepth, learningRate, regLambda, 0.0, 1.0,
                    subsample, colsampleBytree, scalePosWeight, seed);
            fallbackModel.fit(X, y);
        }
    }

    @Override
    public boolean implementsMoreEfficientBatchPrediction() {
        return true;
    }

    @Override
    public double[][] distributionsForInstances(Instances batch) throws Exception {
        int n = batch.numInstances();
        double[][] dists = new double[n][2];
        if (n == 0) return dists;

        if (usedNative) {
            if (cachedBooster == null && nativeModelBytes != null) {
                cachedBooster = XGBoost.loadModel(nativeModelBytes);
            }
            float[] flat = new float[n * numEncodedCols];
            for (int r = 0; r < n; r++) {
                encodeRowFloat(batch.instance(r), flat, r * numEncodedCols);
            }
            DMatrix dbatch = new DMatrix(flat, n, numEncodedCols, Float.NaN);
            try {
                float[][] preds = cachedBooster.predict(dbatch);
                for (int r = 0; r < n; r++) {
                    double pYes = Math.max(0.0, Math.min(1.0, preds[r][0]));
                    dists[r][positiveClassIdx] = pYes;
                    dists[r][1 - positiveClassIdx] = 1.0 - pYes;
                }
            } finally {
                dbatch.dispose();
            }
        } else {
            double[] row = new double[numEncodedCols];
            for (int r = 0; r < n; r++) {
                Arrays.fill(row, 0.0);
                encodeRowDouble(batch.instance(r), row);
                double pYes = Math.max(0.0, Math.min(1.0, fallbackModel.predictProbaRow(row)));
                dists[r][positiveClassIdx] = pYes;
                dists[r][1 - positiveClassIdx] = 1.0 - pYes;
            }
        }
        return dists;
    }

    @Override
    public double[] distributionForInstance(Instance instance) throws Exception {
        double pYes;
        if (usedNative) {
            if (cachedBooster == null && nativeModelBytes != null) {
                cachedBooster = XGBoost.loadModel(nativeModelBytes);
            }
            float[] row = new float[numEncodedCols];
            encodeRowFloat(instance, row, 0);
            DMatrix drow = new DMatrix(row, 1, numEncodedCols, Float.NaN);
            try {
                pYes = cachedBooster.predict(drow)[0][0];
            } finally {
                drow.dispose();
            }
        } else {
            double[] row = new double[numEncodedCols];
            encodeRowDouble(instance, row);
            pYes = fallbackModel.predictProbaRow(row);
        }
        pYes = Math.max(0.0, Math.min(1.0, pYes));
        double[] dist = new double[2];
        dist[positiveClassIdx] = pYes;
        dist[1 - positiveClassIdx] = 1.0 - pYes;
        return dist;
    }

    private void encodeRowFloat(Instance inst, float[] out, int offset) {
        int col = 0;
        for (int a = 0; a < numInputAttrs; a++) {
            if (a == classIdx) continue;
            if (isNominal[a]) {
                if (!inst.isMissing(a)) {
                    int v = (int) inst.value(a);
                    if (v >= 0 && v < nominalCard[a]) {
                        out[offset + col + v] = 1.0f;
                    }
                }
                col += nominalCard[a];
            } else {
                out[offset + col] = inst.isMissing(a) ? Float.NaN : (float) inst.value(a);
                col++;
            }
        }
    }

    private void encodeRowDouble(Instance inst, double[] out) {
        int col = 0;
        for (int a = 0; a < numInputAttrs; a++) {
            if (a == classIdx) continue;
            if (isNominal[a]) {
                if (!inst.isMissing(a)) {
                    int v = (int) inst.value(a);
                    if (v >= 0 && v < nominalCard[a]) {
                        out[col + v] = 1.0;
                    }
                }
                col += nominalCard[a];
            } else {
                out[col] = inst.isMissing(a) ? 0.0 : inst.value(a);
                col++;
            }
        }
    }

    @Override
    public String toString() {
        return String.format(Locale.ROOT,
                "XGBoostWekaClassifier(rounds=%d, depth=%d, eta=%.2f, scale_pos_weight=%.1f, native=%b)",
                numRounds, maxDepth, learningRate, scalePosWeight, usedNative);
    }
}
