// code by gemini
package ch.alpine.subnet.lay;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.ArrayPad;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.io.MathematicaFormat;

public class ZeroPad1DLayer implements NetLayer, Serializable {
  private final int padLeft;
  private final int padRight;
  private transient int origLength;

  public ZeroPad1DLayer(int padLeft, int padRight) {
    this.padLeft = Integers.requirePositiveOrZero(padLeft);
    this.padRight = Integers.requirePositiveOrZero(padRight);
  }

  public ZeroPad1DLayer(int padBoth) {
    this(padBoth, padBoth);
  }

  private Tensor pad(Tensor tensor, boolean batch) {
    int rank = new Dimensions(tensor).rank();
    List<Integer> ante = new ArrayList<>(Collections.nCopies(rank, 0));
    List<Integer> post = new ArrayList<>(Collections.nCopies(rank, 0));
    int lenDim = batch ? 1 : 0;
    ante.set(lenDim, padLeft);
    post.set(lenDim, padRight);
    return ArrayPad.of(tensor, ante, post);
  }

  @Override
  public Tensor forward(Tensor x) {
    origLength = x.length();
    return pad(x, false);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    origLength = X.length() == 0 ? 0 : X.get(0).length();
    return pad(X, true);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return gradOutput.extract(padLeft, padLeft + origLength);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    return TensorMap.of(entry -> entry.extract(padLeft, padLeft + origLength), gradOutput);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("ZeroPad1D", padLeft, padRight);
  }
}
