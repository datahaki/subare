// code by gemini
package ch.alpine.subnet.lay.att;

import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.ResidualLayer;
import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorZip;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Transpose;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.sca.pow.Sqrt;

/** for use in {@link ResidualLayer} */
public class SelfAttentionLayer extends RopeNetLayer {
  /** @param d_model dimension(1) of input and output
   * @param d_k
   * @param causal
   * @param rope
   * @return */
  public static TrainableNetLayer of(int d_model, int d_k, boolean causal, boolean rope) {
    return new SelfAttentionLayer(d_model, d_k, causal, rope, 10000.0);
  }

  public static TrainableNetLayer of(int d_model, int d_k, boolean causal, boolean rope, double base) {
    return new SelfAttentionLayer(d_model, d_k, causal, rope, base);
  }

  private record StepCache(Tensor x, Tensor qRot, Tensor kRot, Tensor v, Tensor p, Tensor pv, Tensor out) {
  }

  private final int d_model;
  private Tensor Wq;
  private Tensor Wk;
  private Tensor Wv;
  private Tensor Wo;
  private transient List<StepCache> caches;
  private transient Tensor gWq;
  private transient Tensor gWk;
  private transient Tensor gWv;
  private transient Tensor gWo;

  private SelfAttentionLayer(int d_model, int d_k, boolean causal, boolean rope, double base) {
    super(d_k, causal, rope, base);
    this.d_model = d_model;
    List<Integer> qkvDims = List.of(d_model, d_k);
    List<Integer> oDims = List.of(d_k, d_model);
    Wq = ConstantArray.of(DoubleScalar.INDETERMINATE, qkvDims);
    Wk = ConstantArray.of(DoubleScalar.INDETERMINATE, qkvDims);
    Wv = ConstantArray.of(DoubleScalar.INDETERMINATE, qkvDims);
    Wo = ConstantArray.of(DoubleScalar.INDETERMINATE, oDims);
  }

  private StepCache attendSingle(Tensor x) {
    Tensor q = x.dot(Wq);
    Tensor k = x.dot(Wk);
    Tensor v = x.dot(Wv);
    Tensor qRot = applyRope(q, false);
    Tensor kRot = applyRope(k, false);
    Tensor p = scoresToP(qRot, kRot);
    Tensor pv = p.dot(v);
    Tensor out = pv.dot(Wo);
    return new StepCache(x, qRot, kRot, v, p, pv, out);
  }

  private Tensor backSingle(Tensor gradOutput, StepCache cache) {
    gWo = gWo.add(Transpose.of(cache.pv()).dot(gradOutput));
    Tensor gradPv = MatrixDotTranspose.of(gradOutput, Wo);
    Tensor dP = MatrixDotTranspose.of(gradPv, cache.v());
    Tensor dV = Transpose.of(cache.p()).dot(gradPv);
    Tensor scaledDs = softmaxBackward(cache.p(), dP);
    Tensor dQRot = scaledDs.dot(cache.kRot());
    Tensor dKRot = Transpose.of(scaledDs).dot(cache.qRot());
    Tensor dQ = applyRope(dQRot, true);
    Tensor dK = applyRope(dKRot, true);
    Tensor xT = Transpose.of(cache.x());
    gWq = gWq.add(xT.dot(dQ));
    gWk = gWk.add(xT.dot(dK));
    gWv = gWv.add(xT.dot(dV));
    Tensor dQTWq = MatrixDotTranspose.of(dQ, Wq);
    Tensor dKTWk = MatrixDotTranspose.of(dK, Wk);
    Tensor dVTWv = MatrixDotTranspose.of(dV, Wv);
    return dQTWq.add(dKTWk).add(dVTWv);
  }

  private void resetGradients() {
    List<Integer> qkvDims = List.of(d_model, d_head); // d_head == d_k
    List<Integer> oDims = List.of(d_head, d_model);
    gWq = Array.numericZeros(qkvDims);
    gWk = Array.numericZeros(qkvDims);
    gWv = Array.numericZeros(qkvDims);
    gWo = Array.numericZeros(oDims);
  }

  @Override
  public Tensor forward(Tensor x) {
    StepCache stepCache = attendSingle(x);
    caches = List.of(stepCache);
    return stepCache.out;
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    caches = X.stream().map(this::attendSingle).toList();
    return Tensor.of(caches.stream().map(StepCache::out), caches.size());
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    resetGradients();
    return backSingle(gradOutput, caches.get(0));
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    resetGradients();
    return TensorZip.of(this::backSingle, gradOutput, caches);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    Scalar sigma = Sqrt.FUNCTION.apply(RealScalar.of(2.0 / d_model));
    Distribution distribution = NormalDistribution.of(sigma.zero(), sigma);
    List<Integer> qkvDims = List.of(d_model, d_head); // d_head == d_k
    List<Integer> oDims = List.of(d_head, d_model);
    Wq = RandomVariate.of(distribution, randomGenerator, qkvDims);
    Wk = RandomVariate.of(distribution, randomGenerator, qkvDims);
    Wv = RandomVariate.of(distribution, randomGenerator, qkvDims);
    Wo = RandomVariate.of(distribution, randomGenerator, oDims);
  }

  @Override
  public Tensor parameters() {
    return Tensors.byRef(Wq, Wk, Wv, Wo);
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    Tensor regGrad = netRegularization.gradient(decayInLoss, parameters());
    return Tensors.byRef( //
        gWq.add(regGrad.ref(0)), //
        gWk.add(regGrad.ref(1)), //
        gWv.add(regGrad.ref(2)), //
        gWo.add(regGrad.ref(3)));
  }

  @Override
  public void step(Tensor delta, boolean decayInLoss, Scalar eta) {
    Tensor W = parameters();
    Tensor dW = netRegularization.addSneakDecay(delta, decayInLoss, W);
    W = W.add(dW.multiply(eta.negate()));
    // ---
    Wq = W.ref(0);
    Wk = W.ref(1);
    Wv = W.ref(2);
    Wo = W.ref(3);
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise("SelfAttention", d_model, attributes(), netRegularization);
  }
}
