// code by jph
package ch.alpine.subnet.run;

import java.util.List;
import java.util.random.RandomGenerator;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.ext.Integers;
import ch.alpine.tensor.pdf.Permute;

public record TrainingData(Tensor xdata, Tensor ydata) {
  public TrainingData {
    Integers.requireEquals(xdata.length(), ydata.length());
  }

  public TrainingData permute(RandomGenerator randomGenerator) {
    TensorUnaryOperator permute = Permute.range(xdata.length(), randomGenerator);
    return new TrainingData( //
        permute.apply(xdata), //
        permute.apply(ydata));
  }

  public TrainingData[] split(double ratio) {
    int length = xdata.length();
    int index = (int) Math.round(xdata.length() * ratio);
    TrainingData trainingData = new TrainingData( //
        xdata.block(List.of(0), List.of(index)), //
        ydata.block(List.of(0), List.of(index)));
    TrainingData validateData = new TrainingData( //
        xdata.block(List.of(index), List.of(length - index)), //
        ydata.block(List.of(index), List.of(length - index)));
    return new TrainingData[] { trainingData, validateData };
  }
}
