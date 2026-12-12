// code by jph
package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.List;
import java.util.stream.Stream;

import ch.alpine.subnet.lay.emb.IdentityLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.ext.MergeIllegal;
import ch.alpine.tensor.io.MathematicaFormat;

/** inspired by
 * <a href="https://reference.wolfram.com/language/ref/NetChain.html">NetChain</a> */
public record NetChain(List<NetLayer> list) implements NetLayer, Serializable {
  /** join all given net layers in the order given.
   * if any of the given net layers are instances of NetChain
   * the sequence of that net chain are brought down onto the first level
   * of the resulting net chain
   * 
   * @param netLayers
   * @return */
  public static NetLayer join(NetLayer... netLayers) {
    return join(Stream.of(netLayers));
  }

  public static NetLayer join(Stream<NetLayer> stream) {
    List<NetLayer> list = stream //
        .flatMap(netLayer -> netLayer instanceof NetChain netChain //
            ? netChain.list().stream()
            : Stream.of(netLayer))
        .filter(netLayer -> !(netLayer instanceof IdentityLayer)) //
        .toList();
    return switch (list.size()) {
    case 0 -> IdentityLayer.INSTANCE;
    case 1 -> list.get(0);
    default -> new NetChain(list);
    };
  }

  public NetChain {
    Throw.unless(!list.isEmpty());
  }

  @Override
  public Tensor forward(Tensor x0) {
    return list.stream() // fold
        .reduce(x0, (x, layer) -> layer.forward(x), MergeIllegal.operator());
  }

  @Override
  public Tensor forwardBatch(Tensor X0) {
    return list.stream() // fold
        .reduce(X0, (X, layer) -> layer.forwardBatch(X), MergeIllegal.operator());
  }

  @Override
  public Tensor back(Tensor grad0) {
    return list.reversed().stream() // fold
        .reduce(grad0, (grad, layer) -> layer.back(grad), MergeIllegal.operator());
  }

  @Override
  public Tensor backBatch(Tensor grad0) {
    return list.reversed().stream() // fold
        .reduce(grad0, (grad, layer) -> layer.backBatch(grad), MergeIllegal.operator());
  }

  @Override
  public Stream<NetLayer> nested() {
    return list.stream();
  }

  @Override
  public final String toString() {
    return MathematicaFormat.concise("NetChain", list.size());
  }
}
