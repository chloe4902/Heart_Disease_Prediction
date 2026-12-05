package edu.iu.heartdisease.utils;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;

/**
 * Helper class for leak-free encoding and imputation of Weka Instances into
 * numeric feature matrices (with one-hot encoding for nominal attributes) and
 * generating stratified k-fold cross-validation splits for external Java ML
 * libraries (SMILE, LightGBM, XGBoost).
 */
public class DataEncodingUtils {

    /**
     * Serializable leak-free encoder and imputer.
     * Call {@link #fitOn(Instances)} strictly on a training split or CV training
     * fold so numeric means and nominal modes are NEVER computed from test or
     * validation data.
     */
    public static class FeatureEncoder implements Serializable {
        private static final long serialVersionUID = 2L;

        public final int numInputAttributes;
        public final int classIndex;
        public final int positiveClassIndex;
        public final boolean[] isNominal;
        public final int[] nominalCard;
        public final double[] trainMeans;
        public final int[] trainModes;
        public final int numEncodedFeatures;
        public final String[] encodedFeatureNames;

        private FeatureEncoder(Instances trainSplit) {
            this.numInputAttributes = trainSplit.numAttributes();
            this.classIndex = trainSplit.classIndex();
            this.positiveClassIndex = ModelUtils.getPositiveClassIndex(trainSplit);
            this.isNominal = new boolean[numInputAttributes];
            this.nominalCard = new int[numInputAttributes];
            this.trainMeans = new double[numInputAttributes];
            this.trainModes = new int[numInputAttributes];

            List<String> names = new ArrayList<>();
            for (int a = 0; a < numInputAttributes; a++) {
                if (a == classIndex) continue;
                Attribute attr = trainSplit.attribute(a);
                if (attr.isNominal()) {
                    isNominal[a] = true;
                    nominalCard[a] = attr.numValues();
                    int[] counts = new int[attr.numValues()];
                    for (int r = 0; r < trainSplit.numInstances(); r++) {
                        Instance inst = trainSplit.instance(r);
                        if (!inst.isMissing(a)) {
                            int v = (int) inst.value(a);
                            if (v >= 0 && v < counts.length) counts[v]++;
                        }
                    }
                    int mode = 0;
                    for (int v = 1; v < counts.length; v++) {
                        if (counts[v] > counts[mode]) mode = v;
                    }
                    trainModes[a] = mode;
                    for (int v = 0; v < attr.numValues(); v++) {
                        names.add(attr.name() + "_" + attr.value(v));
                    }
                } else {
                    isNominal[a] = false;
                    nominalCard[a] = 1;
                    double sum = 0.0;
                    int cnt = 0;
                    for (int r = 0; r < trainSplit.numInstances(); r++) {
                        Instance inst = trainSplit.instance(r);
                        if (!inst.isMissing(a)) {
                            sum += inst.value(a);
                            cnt++;
                        }
                    }
                    trainMeans[a] = (cnt > 0) ? (sum / cnt) : 0.0;
                    names.add(attr.name());
                }
            }
            this.numEncodedFeatures = names.size();
            this.encodedFeatureNames = names.toArray(new String[0]);
        }

        /**
         * Fits a fresh FeatureEncoder (schema + train-only numeric means and
         * nominal modes) strictly on the given training split.
         */
        public static FeatureEncoder fitOn(Instances trainSplit) {
            return new FeatureEncoder(trainSplit);
        }

        public double[][] encodeFeaturesDouble(Instances data) {
            int n = data.numInstances();
            double[][] X = new double[n][numEncodedFeatures];
            for (int r = 0; r < n; r++) {
                Instance inst = data.instance(r);
                int col = 0;
                for (int a = 0; a < numInputAttributes; a++) {
                    if (a == classIndex) continue;
                    if (isNominal[a]) {
                        int valIdx = inst.isMissing(a) ? trainModes[a] : (int) inst.value(a);
                        if (valIdx >= 0 && valIdx < nominalCard[a]) {
                            X[r][col + valIdx] = 1.0;
                        }
                        col += nominalCard[a];
                    } else {
                        X[r][col] = inst.isMissing(a) ? trainMeans[a] : inst.value(a);
                        col++;
                    }
                }
            }
            return X;
        }

        public int[] encodeLabels(Instances data) {
            int n = data.numInstances();
            int[] y = new int[n];
            for (int r = 0; r < n; r++) {
                Instance inst = data.instance(r);
                if (inst.classIsMissing()) {
                    throw new IllegalStateException("Missing target class at row " + r);
                }
                int cls = (int) inst.classValue();
                y[r] = (cls == positiveClassIndex) ? 1 : 0;
            }
            return y;
        }
    }

    // Generates deterministic stratified fold assignments (0 .. numFolds-1)
    public static int[] createStratifiedFolds(int[] y, int numFolds, int seed) {
        List<Integer> posIdx = new ArrayList<>();
        List<Integer> negIdx = new ArrayList<>();
        for (int i = 0; i < y.length; i++) {
            if (y[i] == 1) posIdx.add(i);
            else negIdx.add(i);
        }
        Random rng = new Random(seed);
        Collections.shuffle(posIdx, rng);
        Collections.shuffle(negIdx, rng);

        int[] foldOf = new int[y.length];
        for (int i = 0; i < posIdx.size(); i++) {
            foldOf[posIdx.get(i)] = i % numFolds;
        }
        for (int i = 0; i < negIdx.size(); i++) {
            foldOf[negIdx.get(i)] = i % numFolds;
        }
        return foldOf;
    }

    /**
     * Extracts a subset of Weka Instances by row index so encoders/imputers can
     * be fitted strictly inside each training fold.
     */
    public static Instances subsetInstances(Instances data, int[] indices) {
        Instances out = new Instances(data, indices.length);
        for (int idx : indices) {
            out.add(data.instance(idx));
        }
        out.setClassIndex(data.classIndex());
        return out;
    }

    public static double[][] subsetRows(double[][] X, int[] indices) {
        double[][] out = new double[indices.length][];
        for (int i = 0; i < indices.length; i++) {
            out[i] = X[indices[i]];
        }
        return out;
    }

    public static int[] subsetInt(int[] y, int[] indices) {
        int[] out = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            out[i] = y[indices[i]];
        }
        return out;
    }

    public static float[] flattenDoubleToFloat(double[][] X) {
        int n = X.length;
        int d = X[0].length;
        float[] flat = new float[n * d];
        for (int i = 0; i < n; i++) {
            int base = i * d;
            for (int j = 0; j < d; j++) {
                flat[base + j] = (float) X[i][j];
            }
        }
        return flat;
    }
}
