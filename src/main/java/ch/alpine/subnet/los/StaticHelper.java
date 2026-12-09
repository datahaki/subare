package ch.alpine.subnet.los;

import java.util.List;

import ch.alpine.tensor.Rational;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.ext.Int;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.red.Mean;

enum StaticHelper {
  ;
  public static NetLoss computeBatch(LossFunction lossFunction, Tensor prediction, Tensor target) {
    int batch_size = Integers.requireEquals(prediction.length(), target.length());
    Int myI = new Int();
    List<NetLoss> list = prediction.stream() //
        .map(pred -> lossFunction.compute(pred, target.get(myI.getAndIncrement()))) //
        .toList();
    Scalar loss = (Scalar) Mean.of(list.stream().map(NetLoss::loss));
    Scalar factor = Rational.of(1, batch_size);
    Tensor gradOutput = Tensor.of(list.stream() //
        .map(NetLoss::gradOutput) //
        .map(grad -> grad.multiply(factor)), batch_size);
    return new NetLoss(loss, gradOutput);
  }
}
