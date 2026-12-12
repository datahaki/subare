// code by gemini, jph
package ch.alpine.subnet.lay.att;

import ch.alpine.subnet.lay.AbstractTrainableNetLayer;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.ext.Cache;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.nrm.SoftmaxVector;
import ch.alpine.tensor.sca.pow.Sqrt;

abstract class RopeNetLayer extends AbstractTrainableNetLayer {
  private static final Scalar NEG_INF = RealScalar.of(-1e9);
  final int d_head;
  private final Scalar scale;
  private final boolean causal;
  private boolean rope;
  private final Cache<Integer, Tensor> cosSinCache;

  public RopeNetLayer(int d_head, boolean causal, boolean rope, double base) {
    if (rope && d_head % 2 != 0)
      throw new IllegalArgumentException("d_head must be even for RoPE: " + d_head);
    this.d_head = d_head;
    this.scale = Sqrt.FUNCTION.apply(DoubleScalar.of(d_head)).reciprocal();
    this.causal = causal;
    this.rope = rope;
    this.cosSinCache = rope //
        ? Cache.of(new CosSinTable(d_head, base), 64)
        : null;
  }

  final Tensor applyRope(Tensor qk, boolean transpose) {
    if (rope) {
      int tLen = qk.length();
      Tensor cosSin = cosSinCache.apply(tLen);
      int d_k = d_head;
      int half = d_k / 2;
      Tensor out = Tensors.reserve(tLen);
      for (int pos = 0; pos < tLen; ++pos) {
        Tensor vec = qk.ref(pos);
        Tensor csRow = cosSin.ref(pos);
        Tensor rot = Tensors.reserve(d_k);
        for (int m = 0; m < half; ++m) {
          Scalar a = vec.Get(2 * m);
          Scalar b = vec.Get(2 * m + 1);
          Scalar c = csRow.Get(m, 0);
          Scalar s = csRow.Get(m, 1);
          if (!transpose) {
            rot.append(a.multiply(c).subtract(b.multiply(s)));
            rot.append(a.multiply(s).add(b.multiply(c)));
          } else {
            rot.append(a.multiply(c).add(b.multiply(s)));
            rot.append(b.multiply(c).subtract(a.multiply(s)));
          }
        }
        out.append(rot);
      }
      return out;
    }
    return qk;
  }

  final Tensor scoresToP(Tensor qRot, Tensor kRot) {
    Tensor scores = MatrixDotTranspose.of(qRot, kRot).multiply(scale);
    int tLen = scores.length();
    if (causal)
      for (int i = 0; i < tLen; ++i)
        for (int j = i + 1; j < tLen; ++j)
          scores.set(NEG_INF, i, j);
    return TensorMap.of(SoftmaxVector::of, scores);
  }

  final Tensor softmaxBackward(Tensor probs, Tensor dProbs) {
    int tLen = probs.length();
    Tensor dS = Array.numericZeros(tLen, tLen);
    for (int i = 0; i < tLen; ++i) {
      Tensor pRow = probs.ref(i);
      Tensor dpRow = dProbs.ref(i);
      Scalar dotPdp = (Scalar) pRow.dot(dpRow);
      for (int j = 0; j < tLen; ++j)
        if (!causal || j <= i)
          dS.set(pRow.Get(j).multiply(dpRow.Get(j).subtract(dotPdp)), i, j);
    }
    return dS.multiply(scale);
  }

  final String attributes() {
    StringBuilder stringBuilder = new StringBuilder();
    stringBuilder.append(d_head);
    if (causal)
      stringBuilder.append(", causal");
    if (rope)
      stringBuilder.append(", rope");
    return stringBuilder.toString();
  }
}
