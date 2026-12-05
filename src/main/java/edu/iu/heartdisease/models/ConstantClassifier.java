package edu.iu.heartdisease.models;

import weka.classifiers.AbstractClassifier;
import weka.core.Capabilities;
import weka.core.Instance;
import weka.core.Instances;

/**
 * Reference classifier that always predicts one fixed class (e.g. "always Yes").
 * Together with ZeroR ("always No") it gives the trivial baselines every real model must beat:
 * always-Yes has Recall = 1.0 and F1 = 0.333 on an 80/20 data set, so a model whose F1(Yes) is below 0.333
 * is not better than guessing "everybody is sick".
 */
public class ConstantClassifier extends AbstractClassifier {
    private static final long serialVersionUID = 1L;

    private final int target;
    private int numClasses = 2;

    public ConstantClassifier(int targetClassIndex) {
        this.target = targetClassIndex;
    }

    @Override
    public Capabilities getCapabilities() {
        Capabilities c = new Capabilities(this);
        c.enableAll();
        return c;
    }

    @Override
    public void buildClassifier(Instances data) {
        numClasses = data.numClasses();
    }

    @Override
    public double[] distributionForInstance(Instance instance) {
        double[] dist = new double[numClasses];
        dist[target] = 1.0;
        return dist;
    }

    @Override
    public String toString() {
        return "Always predicts class index " + target;
    }
}
