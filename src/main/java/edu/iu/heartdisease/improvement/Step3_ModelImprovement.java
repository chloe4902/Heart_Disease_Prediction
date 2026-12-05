package edu.iu.heartdisease.improvement;
import edu.iu.heartdisease.models.external.XGBoostModel;
import edu.iu.heartdisease.utils.ModelUtils;
import edu.iu.heartdisease.utils.ModelUtils.ModelResult;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import weka.attributeSelection.InfoGainAttributeEval;
import weka.attributeSelection.Ranker;
import weka.classifiers.Classifier;
import weka.classifiers.CostMatrix;
import weka.classifiers.meta.AttributeSelectedClassifier;
import weka.classifiers.meta.CostSensitiveClassifier;
import weka.classifiers.meta.FilteredClassifier;
import weka.classifiers.meta.Vote;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.clusterers.SimpleKMeans;
import weka.core.Instances;
import weka.core.SelectedTag;
import weka.filters.supervised.instance.ClassBalancer;
import weka.filters.unsupervised.attribute.AddCluster;

/**
 * Step 3: Model Improvement Pipeline (Focused on J48, RandomForest, and XGBoost).
 *
 * Addresses the 80/20 class imbalance and weak feature signal through:
 *   1. Class imbalance handling (Cost-Sensitive Learning, ClassBalancer,
 *      and class-weighted XGBoost)
 *   2. Clustering-based feature enrichment (SimpleKMeans via AddCluster)
 *      and Feature Selection (InfoGain + Ranker)
 *   3. Hyperparameter tuning and Ensemble Learning (Soft-Voting RF + J48)
 */
public class Step3_ModelImprovement {

    public static CostMatrix buildCostMatrix(Instances data, double fnCost, double fpCost) {
        int yesIdx = ModelUtils.getPositiveClassIndex(data);
        int noIdx = (yesIdx == 0) ? 1 : 0;
        CostMatrix matrix = new CostMatrix(2);
        matrix.setElement(noIdx, noIdx, 0.0);
        matrix.setElement(yesIdx, yesIdx, 0.0);
        matrix.setElement(noIdx, yesIdx, fpCost);
        matrix.setElement(yesIdx, noIdx, fnCost);
        return matrix;
    }

    public static CostSensitiveClassifier makeCostSensitive(
            Classifier base, Instances data, double fnCost, double fpCost, boolean minimizeExpectedCost) {
        CostSensitiveClassifier csc = new CostSensitiveClassifier();
        csc.setClassifier(base);
        csc.setCostMatrix(buildCostMatrix(data, fnCost, fpCost));
        csc.setMinimizeExpectedCost(minimizeExpectedCost);
        csc.setSeed(ModelUtils.RANDOM_SEED);
        return csc;
    }

    public static List<ModelResult> runAllImprovements(
            Instances cleanData, Instances trainData, Instances testData, String modelDir) throws Exception {

        List<ModelResult> results = new ArrayList<>();

        System.out.println("============================================================");
        System.out.println("STEP 3: MODEL IMPROVEMENT EXPERIMENTS (J48, RF, XGBoost)");
        System.out.println("============================================================");

        // ------------------------------------------------------------------
        // STRATEGY 1: Class Imbalance Handling (Cost-Sensitive & Resampling)
        // ------------------------------------------------------------------

        // 1a. Cost-Sensitive Tuned Decision Tree (J48)
        J48 tunedJ48 = new J48();
        tunedJ48.setConfidenceFactor(0.10f);
        tunedJ48.setMinNumObj(10);
        Classifier csJ48 = makeCostSensitive(tunedJ48, cleanData, 4.0, 1.0, false);
        ModelResult r1 = ModelUtils.evaluateWekaModel(
                csJ48, cleanData, trainData, testData,
                "Decision Tree (Cost-Sensitive + Tuned)",
                "Step3_Imbalance_Tuning",
                "DECISIONTREE_IMPROVED",
                modelDir,
                "CostSensitive J48 (4:1 FN:FP reweighting, C=0.10, M=10)");
        ModelUtils.printSingleResult(r1);
        results.add(r1);

        // 1b. Cost-Sensitive Tuned Random Forest
        RandomForest tunedRf = new RandomForest();
        tunedRf.setNumIterations(150);
        tunedRf.setMaxDepth(8);
        tunedRf.setNumFeatures(5);
        tunedRf.setSeed(ModelUtils.RANDOM_SEED);
        tunedRf.setNumExecutionSlots(0);
        Classifier csRf = makeCostSensitive(tunedRf, cleanData, 4.0, 1.0, true);
        ModelResult r2 = ModelUtils.evaluateWekaModel(
                csRf, cleanData, trainData, testData,
                "Random Forest (Cost-Sensitive + Tuned)",
                "Step3_Imbalance_Tuning",
                "RANDOMFOREST_IMPROVED",
                modelDir,
                "CostSensitive RandomForest (150 trees, maxDepth=8, K=5, 4:1 cost)");
        ModelUtils.printSingleResult(r2);
        results.add(r2);

        // 1c. ClassBalancer + Random Forest
        FilteredClassifier cbRf = new FilteredClassifier();
        cbRf.setFilter(new ClassBalancer());
        RandomForest rfForCb = new RandomForest();
        rfForCb.setNumIterations(100);
        rfForCb.setMaxDepth(8);
        rfForCb.setSeed(ModelUtils.RANDOM_SEED);
        rfForCb.setNumExecutionSlots(0);
        cbRf.setClassifier(rfForCb);
        ModelResult r3 = ModelUtils.evaluateWekaModel(
                cbRf, cleanData, trainData, testData,
                "ClassBalancer + Random Forest",
                "Step3_Imbalance_Tuning",
                "CLASSBALANCER_RF_IMPROVED",
                modelDir,
                "FilteredClassifier(ClassBalancer -> RandomForest maxDepth=8)");
        ModelUtils.printSingleResult(r3);
        results.add(r3);

        // ------------------------------------------------------------------
        // STRATEGY 2: Clustering (K-Means) and Feature Selection
        // ------------------------------------------------------------------

        // 2a. K-Means Clustering (AddCluster, k=4) + Cost-Sensitive Random Forest
        SimpleKMeans kmeans = new SimpleKMeans();
        kmeans.setNumClusters(4);
        kmeans.setSeed(ModelUtils.RANDOM_SEED);
        AddCluster addCluster = new AddCluster();
        addCluster.setClusterer(kmeans);
        addCluster.setIgnoredAttributeIndices("last");

        RandomForest rfCluster = new RandomForest();
        rfCluster.setNumIterations(100);
        rfCluster.setMaxDepth(8);
        rfCluster.setSeed(ModelUtils.RANDOM_SEED);
        rfCluster.setNumExecutionSlots(0);

        FilteredClassifier kmeansRf = new FilteredClassifier();
        kmeansRf.setFilter(addCluster);
        kmeansRf.setClassifier(makeCostSensitive(rfCluster, cleanData, 4.0, 1.0, true));

        ModelResult r4 = ModelUtils.evaluateWekaModel(
                kmeansRf, cleanData, trainData, testData,
                "K-Means (k=4) + Cost-Sensitive RF",
                "Step3_Clustering_FS",
                "KMEANS_RF_IMPROVED",
                modelDir,
                "AddCluster(SimpleKMeans k=4, ignoring class) + CostSensitive RF");
        ModelUtils.printSingleResult(r4);
        results.add(r4);

        // 2b. Feature Selection (InfoGain Top-10) + Cost-Sensitive Random Forest
        AttributeSelectedClassifier fsRf = new AttributeSelectedClassifier();
        fsRf.setEvaluator(new InfoGainAttributeEval());
        Ranker ranker = new Ranker();
        ranker.setNumToSelect(10);
        fsRf.setSearch(ranker);
        RandomForest rfFs = new RandomForest();
        rfFs.setNumIterations(100);
        rfFs.setMaxDepth(8);
        rfFs.setSeed(ModelUtils.RANDOM_SEED);
        rfFs.setNumExecutionSlots(0);
        fsRf.setClassifier(makeCostSensitive(rfFs, cleanData, 4.0, 1.0, true));

        ModelResult r5 = ModelUtils.evaluateWekaModel(
                fsRf, cleanData, trainData, testData,
                "InfoGain Top-10 FS + Cost-Sens RF",
                "Step3_Clustering_FS",
                "FEATURESEL_RF_IMPROVED",
                modelDir,
                "AttributeSelectedClassifier(InfoGain Top-10 -> CostSensitive RF)");
        ModelUtils.printSingleResult(r5);
        results.add(r5);

        // ------------------------------------------------------------------
        // STRATEGY 3: Ensemble Learning (Voting & Balanced XGBoost)
        // ------------------------------------------------------------------

        // 3a. Soft-Voting Ensemble (RandomForest + J48) with Cost-Sensitive Wrapper
        Vote vote = new Vote();
        vote.setCombinationRule(new SelectedTag(Vote.AVERAGE_RULE, Vote.TAGS_RULES));
        RandomForest rfVote = new RandomForest();
        rfVote.setNumIterations(100);
        rfVote.setMaxDepth(8);
        rfVote.setSeed(ModelUtils.RANDOM_SEED);
        rfVote.setNumExecutionSlots(0);
        J48 j48Vote = new J48();
        j48Vote.setConfidenceFactor(0.10f);
        j48Vote.setMinNumObj(10);
        vote.setClassifiers(new Classifier[]{ rfVote, j48Vote });

        Classifier csVote = makeCostSensitive(vote, cleanData, 4.0, 1.0, true);
        ModelResult r6 = ModelUtils.evaluateWekaModel(
                csVote, cleanData, trainData, testData,
                "Voting Ensemble RF+J48 (Cost-Sensitive)",
                "Step3_Ensemble",
                "ENSEMBLE_VOTING_IMPROVED",
                modelDir,
                "CostSensitive Soft-Voting (RF + J48, 4:1 cost)");
        ModelUtils.printSingleResult(r6);
        results.add(r6);

        // 3b. Balanced External Boosting Model (XGBoost)
        ModelResult r7 = XGBoostModel.runBalanced(cleanData, trainData, testData, modelDir);
        ModelUtils.printSingleResult(r7);
        results.add(r7);

        return results;
    }

    public static void main(String[] args) throws Exception {
        String cleanPath = args.length > 0 ? args[0] : ModelUtils.DEFAULT_CLEAN_PATH;
        String trainPath = args.length > 1 ? args[1] : ModelUtils.DEFAULT_TRAIN_PATH;
        String testPath = args.length > 2 ? args[2] : ModelUtils.DEFAULT_TEST_PATH;
        String modelDir = args.length > 3 ? args[3] : ModelUtils.DEFAULT_MODEL_DIR;
        String csvOut = args.length > 4 ? args[4]
                : Paths.get("results", "java_eval", "step3_improvement_results.csv").toString();

        Instances cleanData = ModelUtils.loadArff(cleanPath);
        Instances trainData = ModelUtils.loadArff(trainPath);
        Instances testData = ModelUtils.loadArff(testPath);

        List<ModelResult> results = runAllImprovements(cleanData, trainData, testData, modelDir);
        ModelUtils.printSummaryTable(results);
        ModelUtils.saveResultsCsv(results, csvOut);
        System.out.println("Saved Step 3 results to: " + csvOut);
    }
}