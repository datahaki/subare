// code by gemini
package ch.alpine.subnet.lay.lin;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.subnet.lay.TrainableNetLayer;
import ch.alpine.subnet.reg.L2Regularization;
import ch.alpine.subnet.reg.NetRegularization;
import ch.alpine.tensor.DoubleScalar;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ConstantArray;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.ext.PackageTestAccess;
import ch.alpine.tensor.io.MathematicaFormat;
import ch.alpine.tensor.lie.TensorProduct;
import ch.alpine.tensor.mat.MatrixDotTranspose;
import ch.alpine.tensor.mat.TransposeMatrixDot;
import ch.alpine.tensor.pdf.Distribution;
import ch.alpine.tensor.pdf.RandomVariate;
import ch.alpine.tensor.pdf.c.NormalDistribution;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.sca.exp.LogisticSigmoid;
import ch.alpine.tensor.sca.pow.Sqrt;
import ch.alpine.tensor.sca.tri.Tanh;

/** Gated Recurrent Unit layer without bias over sequences:
 * - z_t = sigmoid(x_t * W_z + h_{t-1} * U_z)
 * - r_t = sigmoid(x_t * W_r + h_{t-1} * U_r)
 * - h~_t = tanh(x_t * W_h + (r_t * h_{t-1}) * U_h)
 * - h_t = (1 - z_t) * h_{t-1} + z_t * h~_t */
public class GRULayer implements TrainableNetLayer, Serializable {
  private record ParamSet(Tensor wz, Tensor wr, Tensor wh, Tensor uz, Tensor ur, Tensor uh) {
    List<Tensor> asList() {
      return List.of(wz, wr, wh, uz, ur, uh);
    }
  }

  private record StepCache( //
      Tensor x, //
      Tensor hPrev, //
      Tensor z, //
      Tensor oneMinusZ, //
      Tensor r, //
      Tensor hCand, //
      Tensor rMaskedHPrev) {
  }

  private record StepBackResult(Tensor nextGradHRec, Tensor gradInput) {
  }

  @PackageTestAccess
  Tensor W_z;
  @PackageTestAccess
  Tensor W_r;
  @PackageTestAccess
  Tensor W_h;
  @PackageTestAccess
  Tensor U_z;
  @PackageTestAccess
  Tensor U_r;
  @PackageTestAccess
  Tensor U_h;
  // ---
  public NetRegularization netRegularization = new L2Regularization(RealScalar.of(0.001));
  // ---
  private transient List<StepCache> caches;
  private transient ParamSet grads;

  public GRULayer(int d_in, int d_hidden) {
    Integers.requirePositive(d_in);
    Integers.requirePositive(d_hidden);
    W_z = ConstantArray.of(DoubleScalar.INDETERMINATE, d_in, d_hidden);
    W_r = ConstantArray.of(DoubleScalar.INDETERMINATE, d_in, d_hidden);
    W_h = ConstantArray.of(DoubleScalar.INDETERMINATE, d_in, d_hidden);
    U_z = ConstantArray.of(DoubleScalar.INDETERMINATE, d_hidden, d_hidden);
    U_r = ConstantArray.of(DoubleScalar.INDETERMINATE, d_hidden, d_hidden);
    U_h = ConstantArray.of(DoubleScalar.INDETERMINATE, d_hidden, d_hidden);
  }

  private ParamSet currentWeights() {
    return new ParamSet(W_z, W_r, W_h, U_z, U_r, U_h);
  }

  private void setWeights(ParamSet p) {
    W_z = p.wz();
    W_r = p.wr();
    W_h = p.wh();
    U_z = p.uz();
    U_r = p.ur();
    U_h = p.uh();
  }

  private static Tensor complement(Tensor t) {
    return t.maps(s -> RealScalar.ONE.subtract(s));
  }

  private Tensor stepForward(Tensor xOrBatch, Tensor hPrev) {
    Tensor z = xOrBatch.dot(W_z).add(hPrev.dot(U_z)).maps(LogisticSigmoid.FUNCTION);
    Tensor r = xOrBatch.dot(W_r).add(hPrev.dot(U_r)).maps(LogisticSigmoid.FUNCTION);
    Tensor rMaskedHPrev = Entrywise.mul().apply(r, hPrev);
    Tensor hCand = xOrBatch.dot(W_h).add(rMaskedHPrev.dot(U_h)).maps(Tanh.FUNCTION);
    Tensor oneMinusZ = complement(z);
    Tensor hNext = Entrywise.mul().apply(oneMinusZ, hPrev).add(Entrywise.mul().apply(z, hCand));
    caches.add(new StepCache(xOrBatch, hPrev, z, oneMinusZ, r, hCand, rMaskedHPrev));
    return hNext;
  }

  @Override
  public Tensor forward(Tensor x) {
    VectorQ.require(x.get(0));
    int seqLen = x.length();
    Tensor h = Array.zeros(U_z.length());
    caches = new ArrayList<>(seqLen);
    Tensor out = Tensors.empty();
    for (int t = 0; t < seqLen; ++t) {
      h = stepForward(x.get(t), h);
      out.append(h);
    }
    return out;
  }

  @Override
  public Tensor forwardBatch(Tensor X) {
    int batchSize = X.length();
    int seqLen = X.get(0).length();
    Tensor H = Array.zeros(batchSize, U_z.length());
    caches = new ArrayList<>(seqLen);
    List<Tensor> seqBuilders = new ArrayList<>(batchSize);
    for (int b = 0; b < batchSize; ++b) {
      seqBuilders.add(Tensors.empty());
    }
    for (int t = 0; t < seqLen; ++t) {
      Tensor X_t = Tensors.empty();
      for (int b = 0; b < batchSize; ++b) {
        X_t.append(X.get(b).get(t));
      }
      H = stepForward(X_t, H);
      for (int b = 0; b < batchSize; ++b) {
        seqBuilders.get(b).append(H.get(b));
      }
    }
    return Tensor.of(seqBuilders.stream());
  }

  private void initZeroGrads() {
    grads = new ParamSet( //
        Array.zeros(Dimensions.of(W_z)), //
        Array.zeros(Dimensions.of(W_r)), //
        Array.zeros(Dimensions.of(W_h)), //
        Array.zeros(Dimensions.of(U_z)), //
        Array.zeros(Dimensions.of(U_r)), //
        Array.zeros(Dimensions.of(U_h)));
  }

  private StepBackResult backStep(StepCache c, Tensor gradExt, Tensor gradHRec, boolean batch) {
    Tensor gradH = gradExt.add(gradHRec);
    Tensor gradHCand = Entrywise.mul().apply(gradH, c.z());
    Tensor gradZ = Entrywise.mul().apply(gradH, c.hCand().subtract(c.hPrev()));
    Tensor nextGradHRec = Entrywise.mul().apply(gradH, c.oneMinusZ());
    Tensor tanhGrad = c.hCand().maps(s -> RealScalar.ONE.subtract(s.multiply(s)));
    Tensor gradA = Entrywise.mul().apply(gradHCand, tanhGrad);
    Tensor gwH = batch ? TransposeMatrixDot.of(c.x(), gradA) : TensorProduct.of(c.x(), gradA);
    Tensor guH = batch ? TransposeMatrixDot.of(c.rMaskedHPrev(), gradA) : TensorProduct.of(c.rMaskedHPrev(), gradA);
    Tensor gradRMMasked = batch ? MatrixDotTranspose.of(gradA, U_h) : U_h.dot(gradA);
    Tensor gradR = Entrywise.mul().apply(gradRMMasked, c.hPrev());
    nextGradHRec = nextGradHRec.add(Entrywise.mul().apply(gradRMMasked, c.r()));
    Tensor sigZGrad = Entrywise.mul().apply(c.z(), complement(c.z()));
    Tensor sigRGrad = Entrywise.mul().apply(c.r(), complement(c.r()));
    Tensor gradGz = Entrywise.mul().apply(gradZ, sigZGrad);
    Tensor gradGr = Entrywise.mul().apply(gradR, sigRGrad);
    Tensor gwZ = batch ? TransposeMatrixDot.of(c.x(), gradGz) : TensorProduct.of(c.x(), gradGz);
    Tensor guZ = batch ? TransposeMatrixDot.of(c.hPrev(), gradGz) : TensorProduct.of(c.hPrev(), gradGz);
    Tensor gwR = batch ? TransposeMatrixDot.of(c.x(), gradGr) : TensorProduct.of(c.x(), gradGr);
    Tensor guR = batch ? TransposeMatrixDot.of(c.hPrev(), gradGr) : TensorProduct.of(c.hPrev(), gradGr);
    grads = new ParamSet( //
        grads.wz().add(gwZ), //
        grads.wr().add(gwR), //
        grads.wh().add(gwH), //
        grads.uz().add(guZ), //
        grads.ur().add(guR), //
        grads.uh().add(guH));
    Tensor recFromGates = batch //
        ? MatrixDotTranspose.of(gradGz, U_z).add(MatrixDotTranspose.of(gradGr, U_r)) //
        : U_z.dot(gradGz).add(U_r.dot(gradGr));
    Tensor gradInput = batch //
        ? MatrixDotTranspose.of(gradGz, W_z).add(MatrixDotTranspose.of(gradGr, W_r)).add(MatrixDotTranspose.of(gradA, W_h)) //
        : W_z.dot(gradGz).add(W_r.dot(gradGr)).add(W_h.dot(gradA));
    return new StepBackResult(nextGradHRec.add(recFromGates), gradInput);
  }

  @Override
  public Tensor back(Tensor gradOutput) {
    initZeroGrads();
    int seqLen = caches.size();
    Tensor gradHRec = Array.zeros(U_z.length());
    Tensor[] gradInputs = new Tensor[seqLen];
    for (int t = seqLen - 1; t >= 0; --t) {
      StepBackResult res = backStep(caches.get(t), gradOutput.get(t), gradHRec, false);
      gradHRec = res.nextGradHRec();
      gradInputs[t] = res.gradInput();
    }
    return Tensors.of(gradInputs);
  }

  @Override
  public Tensor backBatch(Tensor gradOutput) {
    initZeroGrads();
    int batchSize = gradOutput.length();
    int seqLen = caches.size();
    Tensor gradHRec = Array.zeros(batchSize, U_z.length());
    List<Tensor> seqGradBuilders = new ArrayList<>(batchSize);
    for (int b = 0; b < batchSize; ++b) {
      seqGradBuilders.add(Tensors.empty());
    }
    Tensor[] stepGradX = new Tensor[seqLen];
    for (int t = seqLen - 1; t >= 0; --t) {
      Tensor gradExt = Tensors.empty();
      for (int b = 0; b < batchSize; ++b) {
        gradExt.append(gradOutput.get(b).get(t));
      }
      StepBackResult res = backStep(caches.get(t), gradExt, gradHRec, true);
      gradHRec = res.nextGradHRec();
      stepGradX[t] = res.gradInput();
    }
    for (int t = 0; t < seqLen; ++t) {
      for (int b = 0; b < batchSize; ++b) {
        seqGradBuilders.get(b).append(stepGradX[t].get(b));
      }
    }
    return Tensor.of(seqGradBuilders.stream());
  }

  private static Tensor sampleNormal(RandomGenerator randomGenerator, List<Integer> dims) {
    int fanIn = dims.get(0);
    Scalar sigma = Sqrt.FUNCTION.apply(Rational.of(2, fanIn));
    Distribution distribution = NormalDistribution.of(RealScalar.ZERO, sigma);
    return RandomVariate.of(distribution, randomGenerator, dims);
  }

  @Override
  public void initialize(RandomGenerator randomGenerator) {
    setWeights(new ParamSet( //
        sampleNormal(randomGenerator, Dimensions.of(W_z)), //
        sampleNormal(randomGenerator, Dimensions.of(W_r)), //
        sampleNormal(randomGenerator, Dimensions.of(W_h)), //
        sampleNormal(randomGenerator, Dimensions.of(U_z)), //
        sampleNormal(randomGenerator, Dimensions.of(U_r)), //
        sampleNormal(randomGenerator, Dimensions.of(U_h))));
  }

  @Override
  public Tensor parameters() {
    ParamSet p = currentWeights();
    return Tensors.byRef(p.wz(), p.wr(), p.wh(), p.uz(), p.ur(), p.uh());
  }

  @Override
  public Tensor gradient(boolean decayInLoss) {
    ParamSet p = currentWeights();
    List<Tensor> wList = p.asList();
    List<Tensor> gList = grads.asList();
    Tensor[] regGrads = new Tensor[wList.size()];
    for (int i = 0; i < wList.size(); ++i) {
      regGrads[i] = gList.get(i).add(netRegularization.gradient(decayInLoss, wList.get(i)));
    }
    return Tensors.byRef(regGrads);
  }

  private Tensor applyWeightStep(Tensor weight, Tensor deltaSlice, Scalar etaNegate, boolean decayInLoss) {
    Tensor dw = deltaSlice.add(netRegularization.sneakDecay(decayInLoss, weight));
    return weight.add(dw.multiply(etaNegate));
  }

  @Override
  public void step(boolean decayInLoss, Tensor delta, Scalar eta) {
    Tensor[] deltas = delta.stream().toArray(Tensor[]::new);
    List<Tensor> wList = currentWeights().asList();
    Scalar etaNegate = eta.negate();
    setWeights(new ParamSet( //
        applyWeightStep(wList.get(0), deltas[0], etaNegate, decayInLoss), //
        applyWeightStep(wList.get(1), deltas[1], etaNegate, decayInLoss), //
        applyWeightStep(wList.get(2), deltas[2], etaNegate, decayInLoss), //
        applyWeightStep(wList.get(3), deltas[3], etaNegate, decayInLoss), //
        applyWeightStep(wList.get(4), deltas[4], etaNegate, decayInLoss), //
        applyWeightStep(wList.get(5), deltas[5], etaNegate, decayInLoss)));
  }

  @Override
  public final Scalar reg_loss(boolean weightDecay) {
    Scalar total = RealScalar.ZERO;
    for (Tensor w : currentWeights().asList()) {
      total = total.add(netRegularization.penalty(weightDecay, w));
    }
    return total;
  }

  @Override
  public String toString() {
    return MathematicaFormat.concise( //
        "GRULayer", //
        W_z.length(), //
        U_z.length(), //
        netRegularization);
  }
}
