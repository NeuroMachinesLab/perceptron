package ai.neuromachines.perceptron.network;

import ai.neuromachines.perceptron.Assert;
import ai.neuromachines.perceptron.math.Matrix;
import ai.neuromachines.perceptron.network.layer.ResponseLayer;
import ai.neuromachines.perceptron.network.layer.Layer;
import ai.neuromachines.perceptron.network.layer.SensorLayer;

import java.util.List;
import java.util.SequencedCollection;

class NetworkImpl implements Network {
    private final List<Layer> layers;

    NetworkImpl(SequencedCollection<Layer> layers) {
        Assert.isTrue(layers.size() > 1, "At least 2 layers expected");
        boolean isOtherLayersAreResponseLayers = layers.stream()
                .skip(1)  // first layer may be SensorLayer or ResponseLayer
                .allMatch(layer -> layer instanceof ResponseLayer);
        Assert.isTrue(isOtherLayersAreResponseLayers, "Layers except first should be ResponseLayer type");
        this.layers = List.copyOf(layers);
    }

    @Override
    public Layer layer(int i) {
        Assert.isTrue(i >= 0 && i < layers.size(), "Incorrect layer index");
        return layers.get(i);
    }

    @Override
    public List<Layer> layers() {
        return layers;
    }

    @Override
    @SuppressWarnings("unchecked")
    public List<ResponseLayer> responseLayers() {
        Object intermediateLayers = layers.subList(1, layers().size());
        return (List<ResponseLayer>) intermediateLayers;  // are checked in constructor
    }

    @Override
    public float[] input() {
        return layers.getFirst().input();
    }

    @Override
    public void input(float[] signal) {
        Assert.isInstanceOf(layers.getFirst(), SensorLayer.class)
                .setInput(signal);
    }

    @Override
    public float[] input(int layerIndex) {
        return layer(layerIndex).input();
    }

    @Override
    public float[] output() {
        return layers.getLast().output();
    }

    @Override
    public float[] output(int layerIndex) {
        return layer(layerIndex).output();
    }

    @Override
    public float[][] weights(int layerIndex) {
        float[][] w = transposedWeights(layerIndex + 1);
        return Matrix.transpose(w);
    }

    private float[][] transposedWeights(int layerIndex) {
        return Assert.isInstanceOf(layer(layerIndex), ResponseLayer.class)
                .weights();

    }

    @Override
    public void propagate() {
        responseLayers().forEach(ResponseLayer::propagate);
    }
}
