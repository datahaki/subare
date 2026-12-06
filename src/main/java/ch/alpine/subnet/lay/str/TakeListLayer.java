// code by jph
package ch.alpine.subnet.lay.str;

import java.io.Serializable;
import java.util.stream.IntStream;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.alg.TakeList;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;

/** @see Flatten1Layer */
public class TakeListLayer implements NetLayer, Serializable {
  private final int[] lengths;

  public TakeListLayer(int... lengths) {
    this.lengths = lengths;
    IntStream.of(lengths).forEach(Integers::requirePositiveOrZero);
  }

  @Override
  public Tensor forward(Tensor x) {
    return TakeList.of(x, lengths);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    return TensorMap.of(this::forward, X);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return Flatten.of(gradOutput, 1);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    return TensorMap.of(this::back, gradOutput);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("TakeListLayer", Integers.asList(lengths));
  }
}
