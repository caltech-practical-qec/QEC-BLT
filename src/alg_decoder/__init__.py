"""
The algorithmic decoders: a config and one DEM's `DemContext` -> a decoder.

    from alg_decoder import config
    from alg_decoder.decoder import Decoder

    dec = Decoder(config.named(config.TUNED), dem)  # dem: a DemContext
    out = dec.decode(det_values, meas_lost)         # out.obs [n_shots, n_obs]

Nothing is re-exported here; import from each module.
"""
