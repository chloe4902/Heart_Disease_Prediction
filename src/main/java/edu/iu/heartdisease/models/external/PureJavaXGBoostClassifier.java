package edu.iu.heartdisease.models.external;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Pure-Java regularized second-order Gradient Boosted Decision Tree classifier
 * following the XGBoost formulation (Chen & Guestrin, 2016):
 * - Second-order Taylor expansion of binary log-loss (gradients g_i, Hessians h_i)
 * - L2 leaf weight regularization (lambda) and split penalty (gamma)
 * - Shrinkage learning rate (eta), row subsampling, column subsampling
 * - Histogram quantile candidate splits and scale_pos_weight for imbalanced data
 *
 * Used automatically as a cross-platform fallback when XGBoost4J native JNI
 * binaries are unavailable for the current OS/architecture (e.g., macOS ARM64).
 */
public class PureJavaXGBoostClassifier implements Serializable {

    private static final long serialVersionUID = 1L;

    private final int nEstimators;
    private final int maxDepth;
    private final double learningRate;
    private final double regLambda;
    private final double gamma;
    private final double minChildWeight;
    private final double subsample;
    private final double colsampleBytree;
    private final double scalePosWeight;
    private final int maxBins;
    private final int seed;

    private double baseScoreLogit;
    private final List<TreeNode> trees = new ArrayList<>();

    private static class TreeNode implements Serializable {
        private static final long serialVersionUID = 1L;
        boolean isLeaf;
        double leafWeight;
        int featureIdx;
        double threshold;
        TreeNode left;
        TreeNode right;
    }

    public PureJavaXGBoostClassifier(
            int nEstimators,
            int maxDepth,
            double learningRate,
            double regLambda,
            double gamma,
            double minChildWeight,
            double subsample,
            double colsampleBytree,
            double scalePosWeight,
            int seed) {
        this.nEstimators = nEstimators;
        this.maxDepth = maxDepth;
        this.learningRate = learningRate;
        this.regLambda = regLambda;
        this.gamma = gamma;
        this.minChildWeight = minChildWeight;
        this.subsample = subsample;
        this.colsampleBytree = colsampleBytree;
        this.scalePosWeight = scalePosWeight;
        this.maxBins = 32;
        this.seed = seed;
    }

    public void fit(double[][] X, int[] y) {
        trees.clear();
        int n = X.length;
        int d = X[0].length;
        Random rng = new Random(seed);

        // Compute weighted initial log-odds
        double weightedPos = 0.0;
        double weightedNeg = 0.0;
        for (int i = 0; i < n; i++) {
            if (y[i] == 1) weightedPos += scalePosWeight;
            else weightedNeg += 1.0;
        }
        double p0 = Math.max(1e-6, Math.min(1.0 - 1e-6, weightedPos / (weightedPos + weightedNeg)));
        this.baseScoreLogit = Math.log(p0 / (1.0 - p0));

        // Precompute quantile candidate thresholds per feature
        double[][] candidates = buildCandidateThresholds(X, d);

        double[] rawScores = new double[n];
        Arrays.fill(rawScores, baseScoreLogit);
        double[] grad = new double[n];
        double[] hess = new double[n];

        for (int t = 0; t < nEstimators; t++) {
            for (int i = 0; i < n; i++) {
                double p = sigmoid(rawScores[i]);
                double w = (y[i] == 1) ? scalePosWeight : 1.0;
                grad[i] = w * (p - y[i]);
                hess[i] = Math.max(1e-6, w * p * (1.0 - p));
            }

            // Row subsampling
            int[] sampleIdx = sampleIndices(n, subsample, rng);
            // Column subsampling
            int[] featureIdx = sampleIndices(d, colsampleBytree, rng);

            TreeNode root = buildTree(X, grad, hess, candidates, sampleIdx, featureIdx, 0);
            trees.add(root);

            for (int i = 0; i < n; i++) {
                rawScores[i] += learningRate * predictTree(root, X[i]);
            }
        }
    }

    public double[] predictProba(double[][] X) {
        int n = X.length;
        double[] probs = new double[n];
        for (int i = 0; i < n; i++) {
            double score = baseScoreLogit;
            for (TreeNode tree : trees) {
                score += learningRate * predictTree(tree, X[i]);
            }
            probs[i] = sigmoid(score);
        }
        return probs;
    }

    public int[] predict(double[][] X, double threshold) {
        double[] probs = predictProba(X);
        int[] preds = new int[probs.length];
        for (int i = 0; i < probs.length; i++) {
            preds[i] = probs[i] >= threshold ? 1 : 0;
        }
        return preds;
    }

    private TreeNode buildTree(
            double[][] X,
            double[] grad,
            double[] hess,
            double[][] candidates,
            int[] rows,
            int[] features,
            int depth) {

        double sumG = 0.0;
        double sumH = 0.0;
        for (int idx : rows) {
            sumG += grad[idx];
            sumH += hess[idx];
        }

        TreeNode node = new TreeNode();
        double leafWeight = -sumG / (sumH + regLambda);

        if (depth >= maxDepth || rows.length < 4 || sumH < minChildWeight) {
            node.isLeaf = true;
            node.leafWeight = leafWeight;
            return node;
        }

        double parentScore = (sumG * sumG) / (sumH + regLambda);
        double bestGain = 0.0;
        int bestFeature = -1;
        double bestThreshold = 0.0;

        for (int f : features) {
            double[] threshList = candidates[f];
            if (threshList.length == 0) continue;

            int numBins = threshList.length + 1;
            double[] binG = new double[numBins];
            double[] binH = new double[numBins];

            for (int r : rows) {
                double val = X[r][f];
                int bin = findBin(threshList, val);
                binG[bin] += grad[r];
                binH[bin] += hess[r];
            }

            double leftG = 0.0;
            double leftH = 0.0;
            for (int b = 0; b < threshList.length; b++) {
                leftG += binG[b];
                leftH += binH[b];
                double rightG = sumG - leftG;
                double rightH = sumH - leftH;

                if (leftH < minChildWeight || rightH < minChildWeight) {
                    continue;
                }
                double gain = 0.5 * (
                        (leftG * leftG) / (leftH + regLambda)
                        + (rightG * rightG) / (rightH + regLambda)
                        - parentScore) - gamma;

                if (gain > bestGain) {
                    bestGain = gain;
                    bestFeature = f;
                    bestThreshold = threshList[b];
                }
            }
        }

        if (bestFeature == -1 || bestGain <= 1e-7) {
            node.isLeaf = true;
            node.leafWeight = leafWeight;
            return node;
        }

        int leftCount = 0;
        for (int r : rows) {
            if (X[r][bestFeature] <= bestThreshold) leftCount++;
        }
        int rightCount = rows.length - leftCount;
        if (leftCount == 0 || rightCount == 0) {
            node.isLeaf = true;
            node.leafWeight = leafWeight;
            return node;
        }

        int[] leftRows = new int[leftCount];
        int[] rightRows = new int[rightCount];
        int li = 0, ri = 0;
        for (int r : rows) {
            if (X[r][bestFeature] <= bestThreshold) leftRows[li++] = r;
            else rightRows[ri++] = r;
        }

        node.isLeaf = false;
        node.featureIdx = bestFeature;
        node.threshold = bestThreshold;
        node.left = buildTree(X, grad, hess, candidates, leftRows, features, depth + 1);
        node.right = buildTree(X, grad, hess, candidates, rightRows, features, depth + 1);
        return node;
    }

    private double[][] buildCandidateThresholds(double[][] X, int d) {
        int n = X.length;
        double[][] result = new double[d][];
        double[] col = new double[n];
        for (int f = 0; f < d; f++) {
            for (int i = 0; i < n; i++) {
                col[i] = X[i][f];
            }
            Arrays.sort(col);
            List<Double> uniq = new ArrayList<>();
            int step = Math.max(1, n / maxBins);
            for (int i = step; i < n; i += step) {
                double mid = 0.5 * (col[i - 1] + col[i]);
                if (col[i] > col[i - 1] && (uniq.isEmpty() || mid > uniq.get(uniq.size() - 1) + 1e-12)) {
                    uniq.add(mid);
                }
            }
            // Fallback for binary/low-cardinality columns (e.g. one-hot 0/1)
            if (uniq.isEmpty() && col[n - 1] > col[0]) {
                uniq.add(0.5 * (col[0] + col[n - 1]));
            }
            result[f] = new double[uniq.size()];
            for (int i = 0; i < uniq.size(); i++) {
                result[f][i] = uniq.get(i);
            }
        }
        return result;
    }

    private static int findBin(double[] thresholds, double val) {
        int lo = 0;
        int hi = thresholds.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (val <= thresholds[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    }

    private static int[] sampleIndices(int total, double ratio, Random rng) {
        if (ratio >= 0.999) {
            int[] all = new int[total];
            for (int i = 0; i < total; i++) all[i] = i;
            return all;
        }
        int k = Math.max(1, (int) Math.round(total * ratio));
        int[] perm = new int[total];
        for (int i = 0; i < total; i++) perm[i] = i;
        for (int i = 0; i < k; i++) {
            int j = i + rng.nextInt(total - i);
            int tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }
        return Arrays.copyOf(perm, k);
    }

    private static double predictTree(TreeNode node, double[] row) {
        TreeNode cur = node;
        while (!cur.isLeaf) {
            cur = (row[cur.featureIdx] <= cur.threshold) ? cur.left : cur.right;
        }
        return cur.leafWeight;
    }

    private static double sigmoid(double z) {
        if (z >= 0) {
            double ez = Math.exp(-z);
            return 1.0 / (1.0 + ez);
        } else {
            double ez = Math.exp(z);
            return ez / (1.0 + ez);
        }
    }
}

