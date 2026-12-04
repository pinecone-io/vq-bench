//! Quantizers: the in-tree catalog the harness runs.

pub mod catalog;
#[cfg(feature = "tieredq")]
mod tieredq;
mod rotation;

/// Register the in-tree quantizer families: declare each `module => Type` and collect
/// it into the registry. Add a family by writing its module (a type implementing
/// [`Quantizer`](crate::Quantizer)) and adding it here — the only registration edit.
macro_rules! quantizers {
    ($($module:ident => $ty:ident),+ $(,)?) => {
        $(mod $module;)+
        /// Every quantizer family the harness can build.
        pub fn quantizers() -> Vec<catalog::QuantizerSpec> {
            {
                let all = vec![$(catalog::QuantizerSpec::of::<$module::$ty>()),+];
                #[cfg(feature = "tieredq")]
                let all = all.into_iter().chain([catalog::QuantizerSpec::of::<tieredq::TieredQ>()]).collect();
                all
            }
        }
    };
}

quantizers! {
    minmax => MinMax,
    scalar => Scalar,
    qjl => Qjl,
    itq => Itq,
    itq_asym => ItqAsym,
    simhash => SimHash,
    eden_mse => EdenMse,
    eden_prod => EdenProd,
    turboquant_mse => TurboquantMse,
    turboquant_prod => TurboquantProd,
    rabitq => RaBitQ,
    e_rabitq => ERaBitQ,
    pq => Pq,
    pq_rr => PqRr,
    opq => Opq,
    opq_p => OpqP,
}
