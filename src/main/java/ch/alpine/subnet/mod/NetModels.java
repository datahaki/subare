// code by jph
package ch.alpine.subnet.mod;

import java.util.List;
import java.util.stream.Stream;

import ch.alpine.subnet.lay.NetChain;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.lay.NetLayers;
import ch.alpine.subnet.lay.SlicedLayer;
import ch.alpine.subnet.lay.SoftmaxLayer;
import ch.alpine.subnet.lay.red.ArgMaxLayer;
import ch.alpine.subnet.lay.sca.SigmoidLayer;
import ch.alpine.subnet.lay.sca.UnitStepLayer;
import ch.alpine.subnet.los.CombinedLoss;
import ch.alpine.subnet.los.LossFunction;
import ch.alpine.subnet.los.SquaredErrorLoss;

public enum NetModels {
  ;
  /** the output of netLayer is a vector of length n
   * where n corresponds to the number of labels for classification
   * 
   * @param netLayers
   * @return layer that outputs vector of length 1 with integer value as entry */
  public static NetModel softmax_argMax(NetLayer... netLayers) {
    ArgMaxLayer argMaxLayer = new ArgMaxLayer();
    return new NetModel( //
        NetChain.join(Stream.concat( //
            Stream.of(netLayers), //
            Stream.of( //
                new SoftmaxLayer(), //
                argMaxLayer))), //
        argMaxLayer.lossFunction());
  }

  // TODO not tested yet
  public static NetModel softTarget(NetLayer... netLayers) {
    SoftmaxLayer softmaxLayer = new SoftmaxLayer();
    return new NetModel( //
        NetChain.join(Stream.concat( //
            Stream.of(netLayers), //
            Stream.of(softmaxLayer))), //
        softmaxLayer.lossFunction());
  }

  /** intended for binary classification tasks
   * 
   * @param netLayers
   * @return */
  public static NetModel logits(NetLayer... netLayers) {
    UnitStepLayer unitStepLayer = new UnitStepLayer();
    return new NetModel( //
        NetChain.join(Stream.concat( //
            Stream.of(netLayers), //
            Stream.of(unitStepLayer))), //
        unitStepLayer.lossFunction());
  }

  /** intended for binary classification tasks
   * even though network layer does not round output to integer values (!)
   * 
   * @param netLayers with final layer that returns a vector of length 1
   * @return */
  public static NetModel sigmoid(NetLayer... netLayers) {
    SigmoidLayer sigmoidLayer = new SigmoidLayer();
    return new NetModel( //
        NetChain.join(Stream.concat( //
            Stream.of(netLayers), //
            Stream.of(sigmoidLayer))), //
        sigmoidLayer.lossFunction());
  }

  /** @param netLayer
   * @return */
  public static List<String> toString(NetModel netModel) {
    List<String> list = NetLayers.toString(netModel.netLayer());
    list.add(netModel.lossFunction().toString());
    return list;
  }

  public static NetModel output(NetLayer prefix, List<NetModel> list) {
    NetLayer netLayer = NetChain.join( //
        prefix, //
        SlicedLayer.of(list.stream().map(NetModel::netLayer).toList()));
    LossFunction lossFunction = new CombinedLoss(list.stream().map(NetModel::lossFunction).toList());
    return new NetModel(netLayer, lossFunction);
  }

  public static NetModel sqError(NetLayer netLayer) {
    return new NetModel(netLayer, SquaredErrorLoss.INSTANCE);
  }
}
