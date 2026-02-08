# Importance-Drop Gain

Positive values mean importance-aware dropping outperforms random dropping.

| codec   | loss_model      | packetization   |   loss_rate |   pesq_gain_vs_random |   stoi_gain_vs_random |
|---------|-----------------|-----------------|-------------|-----------------------|-----------------------|
| mimi    | iid             | codec_frame     |      0.0100 |               -0.0504 |               -0.0034 |
| mimi    | iid             | rtp_20ms        |      0.0100 |               -0.0504 |               -0.0034 |
| mimi    | gilbert_elliott | codec_frame     |      0.0300 |               -0.0396 |               -0.0026 |
| mimi    | gilbert_elliott | rtp_20ms        |      0.0300 |               -0.0396 |               -0.0026 |
| mimi    | iid             | codec_frame     |      0.0300 |               -0.1771 |               -0.0192 |
| mimi    | iid             | rtp_20ms        |      0.0300 |               -0.1771 |               -0.0192 |
| mimi    | gilbert_elliott | codec_frame     |      0.0500 |               -0.0749 |               -0.0059 |
| mimi    | gilbert_elliott | rtp_20ms        |      0.0500 |               -0.0749 |               -0.0059 |
| mimi    | iid             | codec_frame     |      0.0500 |               -0.2122 |               -0.0322 |
| mimi    | iid             | rtp_20ms        |      0.0500 |               -0.2122 |               -0.0322 |
| mimi    | gilbert_elliott | codec_frame     |      0.1000 |               -0.1290 |               -0.0164 |
| mimi    | gilbert_elliott | rtp_20ms        |      0.1000 |               -0.1290 |               -0.0164 |
| mimi    | iid             | codec_frame     |      0.1000 |               -0.2580 |               -0.0446 |
| mimi    | iid             | rtp_20ms        |      0.1000 |               -0.2580 |               -0.0446 |
| mimi    | iid             | codec_frame     |      0.2000 |               -0.1948 |               -0.0680 |
| mimi    | iid             | rtp_20ms        |      0.2000 |               -0.1948 |               -0.0680 |
