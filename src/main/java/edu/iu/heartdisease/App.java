package edu.iu.heartdisease;

import edu.iu.heartdisease.evaluation.Step2_BaselineModels;
import edu.iu.heartdisease.evaluation.Step4_ModelEvaluation;
import edu.iu.heartdisease.improvement.Step3_ModelImprovement;
import edu.iu.heartdisease.preprocessing.Step1_PreProcessing;
import java.nio.file.Paths;
import java.util.Arrays;
import weka.core.Version;

/**
 * Unified CLI entry point for the Heart Disease Prediction Data Mining Framework.
 *
 * Usage:
 *   java ... edu.iu.heartdisease.App [command] [args...]
 *
 * Commands:
 *   step1 [rawCsv] [processedDir]
 *   step2 [cleanArff] [trainArff] [testArff] [modelDir] [csvOut]
 *   step3 [cleanArff] [trainArff] [testArff] [modelDir] [csvOut]
 *   step4 [cleanArff] [trainArff] [testArff] [modelDir] [resultsDir]
 *   all   [rawCsv] [processedDir] [modelDir] [resultsDir]
 *
 * All path arguments accept both relative and absolute file paths.
 */
public class App {

    public static void main(String[] args) throws Exception {
        System.out.println("===================================================");
        System.out.println(" Heart Disease Prediction ");
        System.out.println("Java: " + System.getProperty("java.version") + " | Weka: " + Version.VERSION);
        System.out.println("===================================================");

        if (args.length == 0) {
            Step4_ModelEvaluation.main(new String[0]);
            return;
        }

        String cmd = args[0].toLowerCase();
        String[] subArgs = Arrays.copyOfRange(args, 1, args.length);

        switch (cmd) {
            case "step1":
                Step1_PreProcessing.main(subArgs);
                break;
            case "step2":
                Step2_BaselineModels.main(subArgs);
                break;
            case "step3":
                Step3_ModelImprovement.main(subArgs);
                break;
            case "step4":
                Step4_ModelEvaluation.main(subArgs);
                break;
            case "all":
                String rawCsv = subArgs.length > 0 ? subArgs[0]
                        : Paths.get("data", "raw", "heart_disease.csv").toString();
                String procDir = subArgs.length > 1 ? subArgs[1]
                        : Paths.get("data", "processed").toString();
                String modelDir = subArgs.length > 2 ? subArgs[2] : "saved_models";
                String resultsDir = subArgs.length > 3 ? subArgs[3]
                        : Paths.get("results", "java_eval").toString();

                Step1_PreProcessing.main(new String[]{ rawCsv, procDir });
                Step4_ModelEvaluation.main(new String[]{
                        Paths.get(procDir, "heart_disease_clean.arff").toString(),
                        Paths.get(procDir, "heart_disease_train.arff").toString(),
                        Paths.get(procDir, "heart_disease_test.arff").toString(),
                        modelDir,
                        resultsDir
                });
                break;
            default:
                Step4_ModelEvaluation.main(args);
                break;
        }
    }
}
