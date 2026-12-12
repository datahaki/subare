// code by gemini
package ch.alpine.subnet.lay.red;

import java.io.Serializable;

import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.red.Total;

public class DeprMeanPoolingLayer implements NetLayer, Serializable {
  private transient Tensor inputCache;

  private static Tensor poolSingle(Tensor seq) {
    int tLen = seq.length();
    return Total.of(seq).multiply(RealScalar.of(tLen).reciprocal());
  }

  private static Tensor unpoolSingle(Tensor gradOut, int tLen, Tensor template) {
    Tensor gradIn = Array.numericZeros(Dimensions.of(template));
    Tensor share = gradOut.multiply(RealScalar.of(tLen).reciprocal());
    for (int t = 0; t < tLen; ++t)
      gradIn.set(share, t);
    return gradIn;
  }

  @Override
  public Tensor forward(Tensor x) {
    return poolSingle(inputCache = x);
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    inputCache = X;
    int batchSize = X.length();
    Tensor out = Tensors.reserve(batchSize);
    for (int b = 0; b < batchSize; ++b)
      out.append(poolSingle(X.ref(b)));
    return out;
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    return unpoolSingle(gradOutput, inputCache.length(), inputCache);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    int batchSize = inputCache.length();
    Tensor gradIn = Array.numericZeros(Dimensions.of(inputCache));
    for (int b = 0; b < batchSize; ++b) {
      Tensor seq = inputCache.ref(b);
      int tLen = seq.length();
      Tensor share = gradOutput.ref(b).multiply(RealScalar.of(tLen).reciprocal());
      for (int t = 0; t < tLen; ++t)
        gradIn.set(share, b, t);
    }
    return gradIn;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("MeanPoolingLayer");
  }
}
