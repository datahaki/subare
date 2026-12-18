// code by jph
package ch.alpine.subnet.lay;

import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;
import java.util.random.RandomGenerator;
import java.util.stream.Stream;

import ch.alpine.extern.PackageTestAccess;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Join;
import ch.alpine.tensor.alg.Transpose;

public enum NetLayers {
  ;
  /** @param netLayer
   * @return all {@link TrainableNetLayer}s including given netLayer and recursively
   * nested in given netLayer */
  public static Stream<TrainableNetLayer> trainableLayers(NetLayer netLayer) {
    return flatten(netLayer) //
        .filter(TrainableNetLayer.class::isInstance) //
        .map(TrainableNetLayer.class::cast);
  }

  /** @param netLayer
   * @return recursively discovers given netlayer and all netlayers nested in given netlayer */
  public static Stream<NetLayer> flatten(NetLayer netLayer) {
    return Stream.concat( //
        Stream.of(netLayer), //
        netLayer.nested().flatMap(NetLayers::flatten));
  }

  /** @param netLayer
   * @param randomGenerator */
  public static void initialize(NetLayer netLayer, RandomGenerator randomGenerator) {
    trainableLayers(netLayer).forEach(layer -> layer.initialize(randomGenerator));
  }

  /** @param netLayer */
  public static void initialize(NetLayer netLayer) {
    initialize(netLayer, ThreadLocalRandom.current());
  }

  /** @param netLayer
   * @return stream of parameters per trainable layer */
  public static Stream<Tensor> parameters(NetLayer netLayer) {
    return trainableLayers(netLayer).map(TrainableNetLayer::parameters);
  }

  /** @param netLayer
   * @param weightDecay
   * @return */
  public static Scalar reg_loss(NetLayer netLayer, boolean weightDecay) {
    return trainableLayers(netLayer) //
        .map(trainableNetLayer -> trainableNetLayer.reg_loss(weightDecay)) //
        .reduce(Scalar::add) //
        .orElse(RealScalar.ZERO);
  }

  public static Tensor parametersAsMatrix(NetLayer netLayer) {
    return parametersAsMatrix(Tensor.of(parameters(netLayer)));
  }

  /** @param netLayer
   * @return matrix */
  public static Tensor parametersAsMatrix(Tensor tensor) {
    List<Tensor> list = new LinkedList<>();
    build(list, tensor);
    List<Dimensions> dims = list.stream() //
        .map(Dimensions::new) //
        .toList();
    { // sanity check!
      for (Dimensions dim : dims)
        Throw.unless(dim.isArray() && dim.rank() == 2);
    }
    int max = dims.stream() //
        .mapToInt(d -> d.list().get(1)) //
        .max() //
        .orElse(0);
    List<Tensor> result = new ArrayList<>();
    for (int i = 0; i < list.size(); ++i) {
      Tensor matrix = list.get(i);
      List<Integer> loc = dims.get(i).list();
      int act = loc.get(1);
      int dif = max - act;
      result.add(0 < dif ? Join.of(1, matrix, Array.zeros(loc.get(0), dif)) : matrix);
    }
    return Join.of(0, result);
  }

  @PackageTestAccess
  static void build(List<Tensor> list, Tensor tensor) {
    Dimensions dimensions = new Dimensions(tensor);
    if (dimensions.isArray()) {
      List<Integer> dims = dimensions.list();
      if (dimensions.rank() == 2) {
        list.add(dims.get(0) > dims.get(1) ? Transpose.of(tensor) : tensor);
        return;
      }
      if (dimensions.rank() == 1 && 0 < dims.get(0)) {
        // promote vector to row matrix
        list.add(Tensors.byRef(tensor));
        return;
      }
      if (dimensions.rank() == 0) {
        // promote scalar to 1x1 matrix
        list.add(Tensors.byRef(Tensors.byRef(tensor)));
        return;
      }
    }
    tensor.forEach(element -> build(list, element));
  }

  /** @param netLayer
   * @return */
  public static List<String> toString(NetLayer netLayer) {
    List<String> list = new LinkedList<>();
    recur(list, 0, netLayer);
    return list;
  }

  // ┊ │ ║ ┆
  private static void recur(List<String> list, int level, NetLayer netLayer) {
    String indent = "┆ ".repeat(level);
    list.add(indent + netLayer);
    for (NetLayer layer : netLayer.nested().toList())
      recur(list, level + 1, layer);
  }
}
