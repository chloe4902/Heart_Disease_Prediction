package edu.iu.heartdisease.models;

import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.classifiers.Classifier;
import weka.classifiers.CostMatrix;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.functions.Logistic;
import weka.classifiers.meta.AttributeSelectedClassifier;
import weka.classifiers.meta.CVParameterSelection;
import weka.classifiers.meta.CostSensitiveClassifier;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.meta.Vote;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.clusterers.SimpleKMeans;
import weka.core.SelectedTag;
import weka.filters.Filter;
import weka.filters.MultiFilter;
import weka.filters.supervised.instance.ClassBalancer;
import weka.filters.supervised.instance.SpreadSubsample;
import weka.filters.unsupervised.attribute.AddCluster;
import weka.filters.unsupervised.attribute.NominalToBinary;
import weka.filters.unsupervised.attribute.PrincipalComponents;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.attribute.Standardize;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Unified Model Factory combining the curated 6 core algorithms (4 Weka + 2 external
 * gradient boosting libraries) with 2 trivial reference baselines and 12 distinct,
 * strictly leakage-free Step 3 improvement pipelines.
 *
 * LEAKAGE CONTROL: every model is wrapped in a FilteredClassifier whose filter chain
 * starts with ReplaceMissingValues. All preprocessing, clustering (K-Means ignoring
 * class), resampling (ClassBalancer / SpreadSubsample), feature selection (InfoGain),
 * dimensionality reduction (PCA), and hyperparameter tuning (Nested CV via
 * CVParameterSelection) are fitted STRICTLY inside each outer training fold.
 */
public final class ModelFactory {

    private ModelFactory() {}

    // Wraps a classifier with in-fold imputation (+ optional encoding/scaling)
    private static Classifier pipeline(Classifier base, boolean encodeAndScale) throws Exception {
        MultiFilter chain = new MultiFilter();
        if (encodeAndScale) {
            chain.setFilters(new Filter[] {new ReplaceMissingValues(), new NominalToBinary(), new Standardize()});
        } else {
            chain.setFilters(new Filter[] {new ReplaceMissingValues()});
        }
        FilteredClassifier fc = new FilteredClassifier();
        fc.setFilter(chain);
        fc.setClassifier(base);
        return fc;
    }

    // Builds a 2x2 cost matrix penalizing False Negatives by fnCost : 1
    private static CostMatrix makeCostMatrix(int positiveIndex, double fnCost) {
        int negativeIndex = 1 - positiveIndex;
        CostMatrix cost = new CostMatrix(2);
        cost.setElement(negativeIndex, positiveIndex, 1.0); // actual No,  predicted Yes
        cost.setElement(positiveIndex, negativeIndex, fnCost); // actual Yes, predicted No
        return cost;
    }

    // Wraps a base learner in Weka's CostSensitiveClassifier
    private static CostSensitiveClassifier makeCostSensitive(
            Classifier base, int positiveIndex, double fnCost, boolean minimizeExpectedCost, long seed) {
        CostSensitiveClassifier csc = new CostSensitiveClassifier();
        csc.setClassifier(base);
        csc.setCostMatrix(makeCostMatrix(positiveIndex, fnCost));
        csc.setMinimizeExpectedCost(minimizeExpectedCost);
        csc.setSeed((int) seed);
        return csc;
    }

    // Creates an in-fold AddCluster(SimpleKMeans) filter ignoring the class column
    private static AddCluster makeInFoldKMeans(int numClusters, long seed) throws Exception {
        SimpleKMeans km = new SimpleKMeans();
        km.setNumClusters(numClusters);
        km.setSeed((int) seed);
        AddCluster addCluster = new AddCluster();
        addCluster.setClusterer(km);
        addCluster.setIgnoredAttributeIndices("last"); // exclude target label from clustering
        return addCluster;
    }

    /**
     * Step 2: 2 Trivial Reference Baselines + 6 Core Baseline Models
     * (J48, RandomForest, LogisticRegression, NaiveBayes, XGBoost, LightGBM).
     */
    public static Map<String, Classifier> step2(long seed, int positiveIndex) throws Exception {
        Map<String, Classifier> m = new LinkedHashMap<>();

        // 2 Trivial Reference Baselines (always kept for honest comparison)
        m.put("ZeroR = always No (reference)", new ZeroR());
        m.put("Always Yes (reference)", new ConstantClassifier(positiveIndex));

        // 4 Weka Baselines
        J48 j48 = new J48();
        j48.setConfidenceFactor(0.25f);
        j48.setMinNumObj(10);
        m.put("Decision Tree (J48)", pipeline(j48, false));

        RandomForest rf = new RandomForest();
        rf.setNumIterations(100);
        rf.setSeed((int) seed);
        rf.setNumExecutionSlots(0);
        m.put("Random Forest", pipeline(rf, false));

        m.put("Logistic Regression", pipeline(new Logistic(), true));

        m.put("Naive Bayes", pipeline(new NaiveBayes(), false));

        // 2 External Gradient Boosting Baselines (native + pure-Java fallback)
        m.put("XGBoost",
                pipeline(new XGBoostWekaClassifier(80, 5, 0.05, 1.0, (int) seed), false));

        m.put("LightGBM",
                pipeline(new LightGBMWekaClassifier(100, 31, 6, 0.05, false, (int) seed), false));

        return m;
    }

    /**
     * Step 3: 12 Curated, Distinct, Leakage-Free Model Improvement Pipelines
     * organized into 4 clear methodological pillars:
     *   A. Direct Imbalance & Tuning Improvement for all 6 Core Families (incl. Nested CV)
     *   B. In-Fold Resampling Comparison (ClassBalancer vs. SpreadSubsample 1:1)
     *   C. Unsupervised K-Means Clustering, InfoGain Feature Selection, and PCA
     *   D. Cost-Sensitive Soft-Voting Ensemble
     */
    public static Map<String, Classifier> step3(long seed, int positiveIndex) throws Exception {
        Map<String, Classifier> m = new LinkedHashMap<>();

        // PILLAR A: Direct Imbalance-Aware & Tuned Upgrade for All 6 Core Models

        // A1. J48 with Nested 5-Fold CV Hyperparameter Tuning + 4:1 Cost-Sensitive Reweighting
        J48 j48Base = new J48();
        j48Base.setMinNumObj(10);
        CVParameterSelection cvps = new CVParameterSelection();
        cvps.setClassifier(j48Base);
        cvps.setNumFolds(5);
        cvps.setSeed((int) seed);
        cvps.addCVParameter("C 0.05 0.25 3"); // tunes pruning C in {0.05, 0.15, 0.25} strictly inside train fold
        m.put("J48 (Cost-Sens 4:1 + Nested CV Tuned)",
                pipeline(makeCostSensitive(cvps, positiveIndex, 4.0, false, seed), false));

        // A2. Regularized Random Forest + 4:1 Cost-Sensitive Bayes Threshold (0.20)
        RandomForest rfTuned = new RandomForest();
        rfTuned.setNumIterations(150);
        rfTuned.setMaxDepth(8);
        rfTuned.setNumFeatures(5);
        rfTuned.setSeed((int) seed);
        rfTuned.setNumExecutionSlots(0);
        m.put("Random Forest (Cost-Sens 4:1 + Tuned)",
                pipeline(makeCostSensitive(rfTuned, positiveIndex, 4.0, true, seed), false));

        // A3. Regularized Logistic Regression + 4:1 Cost-Sensitive Bayes Threshold (0.20)
        Logistic lrReg = new Logistic();
        lrReg.setRidge(1.0);
        m.put("Logistic Regression (Cost-Sens 4:1)",
                pipeline(makeCostSensitive(lrReg, positiveIndex, 4.0, true, seed), true));

        // A4. Naive Bayes + 4:1 Cost-Sensitive Bayes Threshold (0.20)
        m.put("Naive Bayes (Cost-Sens 4:1)",
                pipeline(makeCostSensitive(new NaiveBayes(), positiveIndex, 4.0, true, seed), false));

        // A5. Class-Weighted XGBoost (scale_pos_weight = 4.0)
        m.put("XGBoost (scale_pos_weight=4.0)",
                pipeline(new XGBoostWekaClassifier(80, 5, 0.05, 4.0, (int) seed), false));

        // A6. Class-Weighted LightGBM (is_unbalance = true)
        m.put("LightGBM (is_unbalance=true)",
                pipeline(new LightGBMWekaClassifier(100, 31, 6, 0.05, true, (int) seed), false));

        // PILLAR B: In-Fold Resampling (Instance Weighting vs. 1:1 Undersampling)

        // B1. ClassBalancer (reweights training classes equally without discarding rows) + RF
        MultiFilter cbFilters = new MultiFilter();
        cbFilters.setFilters(new Filter[] {new ReplaceMissingValues(), new ClassBalancer()});
        RandomForest rfCb = new RandomForest();
        rfCb.setNumIterations(100);
        rfCb.setMaxDepth(8);
        rfCb.setSeed((int) seed);
        rfCb.setNumExecutionSlots(0);
        FilteredClassifier cbRf = new FilteredClassifier();
        cbRf.setFilter(cbFilters);
        cbRf.setClassifier(rfCb);
        m.put("ClassBalancer + Random Forest", cbRf);

        // B2. SpreadSubsample (1:1 majority undersampling strictly inside train fold) + Logistic
        SpreadSubsample spread = new SpreadSubsample();
        spread.setDistributionSpread(1.0);
        spread.setRandomSeed((int) seed);
        MultiFilter ssFilters = new MultiFilter();
        ssFilters.setFilters(new Filter[] {
                new ReplaceMissingValues(), spread, new NominalToBinary(), new Standardize()
        });
        Logistic lrSpread = new Logistic();
        lrSpread.setRidge(1.0);
        FilteredClassifier ssLr = new FilteredClassifier();
        ssLr.setFilter(ssFilters);
        ssLr.setClassifier(lrSpread);
        m.put("SpreadSubsample (1:1) + Logistic", ssLr);

        // PILLAR C: Clustering (K-Means), Feature Selection (InfoGain), and PCA

        // C1. Unsupervised K-Means Clustering (k=4, ignoring target) + Cost-Sensitive RF
        MultiFilter kmFilters = new MultiFilter();
        kmFilters.setFilters(new Filter[] {new ReplaceMissingValues(), makeInFoldKMeans(4, seed)});
        RandomForest rfKm = new RandomForest();
        rfKm.setNumIterations(100);
        rfKm.setMaxDepth(8);
        rfKm.setSeed((int) seed);
        rfKm.setNumExecutionSlots(0);
        FilteredClassifier kmRf = new FilteredClassifier();
        kmRf.setFilter(kmFilters);
        kmRf.setClassifier(makeCostSensitive(rfKm, positiveIndex, 4.0, true, seed));
        m.put("K-Means (k=4) + Cost-Sens RF", kmRf);

        // C2. Information Gain Top-10 Feature Selection + Cost-Sensitive RF
        Ranker ranker = new Ranker();
        ranker.setNumToSelect(10);
        RandomForest rfFs = new RandomForest();
        rfFs.setNumIterations(100);
        rfFs.setMaxDepth(8);
        rfFs.setSeed((int) seed);
        rfFs.setNumExecutionSlots(0);
        AttributeSelectedClassifier ascRf = new AttributeSelectedClassifier();
        ascRf.setEvaluator(new InfoGainAttributeEval());
        ascRf.setSearch(ranker);
        ascRf.setClassifier(makeCostSensitive(rfFs, positiveIndex, 4.0, true, seed));
        m.put("InfoGain Top-10 FS + Cost-Sens RF", pipeline(ascRf, false));

        // C3. Principal Component Analysis (95% variance) + Cost-Sensitive Logistic
        PrincipalComponents pca = new PrincipalComponents();
        pca.setVarianceCovered(0.95);
        pca.setMaximumAttributes(15);
        MultiFilter pcaFilters = new MultiFilter();
        pcaFilters.setFilters(new Filter[] {new ReplaceMissingValues(), pca});
        Logistic lrPca = new Logistic();
        lrPca.setRidge(1.0);
        FilteredClassifier pcaLr = new FilteredClassifier();
        pcaLr.setFilter(pcaFilters);
        pcaLr.setClassifier(makeCostSensitive(lrPca, positiveIndex, 4.0, true, seed));
        m.put("PCA (95% var) + Cost-Sens Logistic", pcaLr);

        // PILLAR D: Cost-Sensitive Soft-Voting Ensemble

        RandomForest rfVote = new RandomForest();
        rfVote.setNumIterations(100);
        rfVote.setMaxDepth(8);
        rfVote.setSeed((int) seed);
        rfVote.setNumExecutionSlots(0);
        Logistic lrVote = new Logistic();
        lrVote.setRidge(1.0);
        Vote vote = new Vote();
        vote.setClassifiers(new Classifier[] {rfVote, lrVote, new NaiveBayes()});
        vote.setCombinationRule(new SelectedTag(Vote.AVERAGE_RULE, Vote.TAGS_RULES));
        m.put("Voting Ensemble (Cost-Sens RF+LR+NB)",
                pipeline(makeCostSensitive(vote, positiveIndex, 4.0, true, seed), true));

        return m;
    }
}
