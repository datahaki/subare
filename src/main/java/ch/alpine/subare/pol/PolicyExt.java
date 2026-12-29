// code by jph
package ch.alpine.subare.pol;

public interface PolicyExt extends Policy, QsaInterfaceSupplier, StateActionCounterSupplier {
  PolicyExt copy();
}
