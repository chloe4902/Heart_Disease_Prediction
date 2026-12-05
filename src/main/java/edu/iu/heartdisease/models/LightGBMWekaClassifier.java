package edu.iu.heartdisease.models;

import com.microsoft.ml.lightgbm.PredictionType;
import edu.iu.heartdisease.preprocessing.DataPreparation;
import io.github.metarank.lightgbm4j.LGBMBooster;
import io.github.metarank.lightgbm4j.LGBMDataset;
import weka.classifiers.AbstractClassifier;
import weka.core.Attribute;
import weka.core.Capabilities;
import weka.core.Instance;
import weka.core.Instances;

import java.util.Arrays;
import java.util.Locale;

/**
 * Weka-compatible LightGBM classifier ({@link AbstractClassifier}) using Metarank's
 * {@code lightgbm4j} 4.6 wrapper so LightGBM runs directly inside the unified Java
 * pipeline ({@link ModelFactory}, {@code FilteredClassifier} in-fold imputation,
 * {@code CrossValidationRunner} 10-fold CV + multi-seed summary, and binary export).
 *
 * Automatically falls back to {@link PureJavaXGBoostClassifier} if native LightGBM
 * binaries or OpenMP/VC++ runtime libraries are unavailable on a host machine.
 */
public class LightGBMWekaClassifier extends AbstractClassifier {

    private static final long serialVersionUID = 1L;
    private static volatile Boolean nativeAvailable = null;

    private final int numRounds;
    private final int numLeaves;
    private final int maxDepth;
    private final double learningRate;
    private final boolean balanced;
    private final int seed;

    // Learned schema metadata (fitted strictly inside buildClassifier on training data)
    private int numInputAttrs;
    private int classIdx;
    private int positiveClassIdx;
    private boolean[] isNominal;
    private int[] nominalCard;
    private int numEncodedCols;
    private boolean usedNative;

    // Serializable representations
    private String nativeModelString;
    private transient LGBMBooster cachedBooster;
    private PureJavaXGBoostClassifier fallbackModel;

    public LightGBMWekaClassifier(int numRounds, int numLeaves, int maxDepth,
                                  double learningRate, boolean balanced, int seed) {
        this.numRounds = numRounds;
        this.numLeaves = numLeaves;
        this.maxDepth = maxDepth;
        this.learningRate = learningRate;
        this.balanced = balanced;
        this.seed = seed;
    }

    private static boolean checkNativeAvailable() {
        if (nativeAvailable != null) return nativeAvailable;
        synchronized (LightGBMWekaClassifier.class) {
            if (nativeAvailable != null) return nativeAvailable;
            try {
                if (!LGBMBooster.isNativeLoaded()) {
                    LGBMBooster.loadNative();
                }
                if (!LGBMBooster.isNativeLoaded()) {
                    nativeAvailable = false;
                    return false;
                }
                // Smoke-test native dataset binding (catches missing libomp/VC++ DLLs)
                try (LGBMDataset probe = LGBMDataset.createFromMat(
                        new float[]{1.0f, 2.0f, 3.0f, 4.0f}, 2, 2, true, "", null)) {
                    probe.setField("label", new float[]{0.0f, 1.0f});
                }
                nativeAvailable = true;
            } catch (Throwable t) {
                System.out.println("[LightGBMWekaClassifier] Native lightgbm4j unavailable on "
                        + System.getProperty("os.name") + "/" + System.getProperty("os.arch")
                        + " (" + t.getClass().getSimpleName() + ": " + t.getMessage()
                        + "); using PureJavaXGBoostClassifier fallback.");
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

        if (cachedBooster != null) {
            cachedBooster.close();
            cachedBooster = null;
        }
        nativeModelString = null;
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
            String params = String.format(Locale.ROOT,
                    "objective=binary metric=auc learning_rate=%.4f num_leaves=%d max_depth=%d "
                    + "min_data_in_leaf=20 feature_fraction=0.8 bagging_fraction=0.8 bagging_freq=1 "
                    + "seed=%d num_threads=4 verbose=-1%s",
                    learningRate, numLeaves, maxDepth, seed,
                    balanced ? " is_unbalance=true" : "");

            try (LGBMDataset dataset = LGBMDataset.createFromMat(flat, n, numEncodedCols, true, "", null)) {
                dataset.setField("label", labels);
                cachedBooster = LGBMBooster.create(dataset, params);
                for (int iter = 0; iter < numRounds; iter++) {
                    if (cachedBooster.updateOneIter()) break;
                }
                nativeModelString = cachedBooster.saveModelToString(
                        0, 0, LGBMBooster.FeatureImportanceType.GAIN);
            }
        } else {
            double[][] X = new double[n][numEncodedCols];
            int[] y = new int[n];
            for (int r = 0; r < n; r++) {
                Instance inst = data.instance(r);
                encodeRowDouble(inst, X[r]);
                y[r] = ((int) inst.classValue() == positiveClassIdx) ? 1 : 0;
            }
            double spw = balanced ? 4.0 : 1.0;
            fallbackModel = new PureJavaXGBoostClassifier(
                    numRounds, Math.min(maxDepth, 5), learningRate, 1.0, 0.0, 5.0,
                    0.8, 0.8, spw, seed);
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
            if (cachedBooster == null && nativeModelString != null) {
                cachedBooster = LGBMBooster.loadModelFromString(nativeModelString);
            }
            float[] flat = new float[n * numEncodedCols];
            for (int r = 0; r < n; r++) {
                encodeRowFloat(batch.instance(r), flat, r * numEncodedCols);
            }
            double[] preds = cachedBooster.predictForMat(
                    flat, n, numEncodedCols, true, PredictionType.C_API_PREDICT_NORMAL);
            for (int r = 0; r < n; r++) {
                double pYes = Math.max(0.0, Math.min(1.0, preds[r]));
                dists[r][positiveClassIdx] = pYes;
                dists[r][1 - positiveClassIdx] = 1.0 - pYes;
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
            if (cachedBooster == null && nativeModelString != null) {
                cachedBooster = LGBMBooster.loadModelFromString(nativeModelString);
            }
            float[] row = new float[numEncodedCols];
            encodeRowFloat(instance, row, 0);
            pYes = cachedBooster.predictForMatSingleRow(row, PredictionType.C_API_PREDICT_NORMAL);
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
                "LightGBMWekaClassifier(rounds=%d, leaves=%d, depth=%d, lr=%.2f, balanced=%b, native=%b)",
                numRounds, numLeaves, maxDepth, learningRate, balanced, usedNative);
    }
}
