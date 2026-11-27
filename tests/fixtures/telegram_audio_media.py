"""Small deterministic Telegram audio inputs for offline tests.

The encoded files were generated from synthetic sine tones with FFmpeg 7.1.
They contain no user audio or external data.
"""

from __future__ import annotations

import base64
import zlib
from types import SimpleNamespace


MIB = 1024 * 1024
MAX_AUDIO_BYTES = 20 * MIB
INLINE_REQUEST_LIMIT_BYTES = 18 * MIB
BOUNDARY_SAMPLE_MIME_TYPE = "audio/alaw"

TRANSCRIPTIONS = {
    "russian": "Доброе утро. Проверим план на сегодня.",
    "english": "Good morning. Let's review today's plan.",
    "mixed": "Доброе утро, team. Начнём с today's priorities.",
}


def _ogg_crc(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = ((crc << 1) ^ (0x04C11DB7 if crc & 0x80000000 else 0)) & 0xFFFFFFFF
    return crc


# Deflate-compressed, short, locally generated, decoder-valid audio files.
_ENCODED = {
    "aac.aac": (
        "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"
    ),
    "aiff.aiff": (
        "eNrt08tvlUUYBvD57vcZYxNJQFMpuimJlzakNCXtORQbKSBIDSie4gLERUsXLDSa056e9kSjCxa1XYiQKD2iEFEWUBcKbU9o"
        "SkNaLwndKEWikGjSZOa7n+/ql5j4TziTTDKLyZv3eZJfz/6D+wBoHMrv7unp3r8ve4NHAQMA+gw8ktMD8O/p63tpV/brRfDf"
        "YeeEAWldbdGbjQXoohmUomXUBAW9qE7KBeFPrhOU49kQ+RW31d5qlkg7Po4FvBnPkFlrm6N7bfUL0a4kZeb5tyVFOaEVjQ44"
        "iUaQidbREHzP2KAdUFrFn/h2ZiyZjcT6gMfZaxYi07iKN2IFnyIvm5/bh903/evhnjgBc9yw2ChPqDf1KtyC2tAqitEl+LtR"
        "1YHKSNeEZ9lyOhczwWveb84567K5CVu4EzPZtcxN1tfOWe/X4NUYpHPsqPCMdFUFWmpMw3voUjZnFbXBLXpVvSl/LDZyw2A+"
        "TsO9/nX3hH3YPE8O4lPZPhvxNDlvIXvNY+sDkZDcYMr8dvFHpUU7YDwG30VDWS4LleCU0aENK29JKv8OU0vS6IX6BW+7Y1jb"
        "yCyeyfoR8DHSbo7YW90WvxLC+AYY5TqFP+TX1Um9CHnUlPWcou+gZyzozWqrtC4MsvMAxLlgym9wVqxVs4OouDdL1orXSGhV"
        "nEGvGjwe1dISm+eJVFSWtTtGGS6isyhE91AvzOu3VVteEo9wPzBM0hV+5HvuGbtiLpBBPIYhbsAT5H3zL/uKu1x/LlxMRpg8"
        "F4hTcqw16QT2owJ6iDx0Gn5rvKFdVD6VuvlrLJvmovH6fW/I2WEVyF28hJsxhw+RJ82CDZzU3xP8HJdAjk2FL+Wn1GN6n/EA"
        "GaiWJashw3igv6Iel58WvuIAyMWjwS/+XhfYjNlPNuND2ZxmvETuWgVnh3eyfj8aT7tYhr8qdStntIvGUfgNOp3t8xD1w6M6"
        "0ZrkRJziQmZnUgpv1Z93V+wr5t/kAzyR5TJwmQyYC/a4+4nvhh8mnQzDfS8ekW+pln4b5lFv1k+IzsFFY0y7o6xIRd5kd6aj"
        "US14wvvCGbQqJMJrWc8M3k0Us8NadZb9hmAy7qI+qA/qg/qgPqgP6oP6oD6oD+qD+qA+qA/qg/qgPqgP6oP6oD6oD+qD+qA+"
        "qA/q4//j4x8vS270"
    ),
    "alaw.pcm": (
        "eNrtz70KglAYxvFbyL6so9bVNDo2CiERQiI4OBR4D5rf71G7mpbAsTGIkBAUwcagSE+X0Vmf4f/wu9zsFCCy7tfNeIbQtKcu"
        "8uCIIXLqbM/yHJr0FePjxhjCpGzMkcAhThiZTXkIAcfux1D6E8Tx7D6rnQjwMcgXam+K0Gy8ud6tCCC1b5cVQ9Ky9PDJWXVa"
        "s/N2GWjii6QPxXk37M6Erf70Egw48d76VujSw925+J29RG3Qpufs+lSRtP+QZHLGrJbUQR3UQR3UQR1/7PgCESl77g=="
    ),
    "flac.flac": (
        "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"
        "TbI="
    ),
    "l16.pcm": (
        "eNrt08tvlFUYBvDvfj/nXTSRBDRI0U1JVNqQ0pT0ArqwsMBLQHGKCxAXLV2w0GimnU470eiCRW0XIiykIwrxwgLqQqHthKY0"
        "pFVJ6EYpEoVEkybnfPf5rn7/h2fxbp+8z5P8OE5YkIfUTaPdakNL2Ic5yGEVWrFslY1prST/LfZw1XQ+hrDmd7i77ArtIieJ"
        "THaQOTrv7PGsoLN5KXkxy/lF6T1V10+ZZdSNp2EMbNiEEfwh2mIe1juUX6UufiKbT5TmUCC6Gw7QWVInW4lOztBX7C/do/47"
        "4Y34YJpxC+Kosl2bMm5ZdbwTOmEdUriC/0R1izN49br8vFDNF1I+ejP4w7vgfGdvIw7pIXxxjr3N+dY7H/wevZFy+YIwLj+n"
        "XjM4M0ez+AFcKXLWoRPvtOrGLe0zZbs4yi2meXwovOGfco/aF+mr5Ezxz1YySy864G4EQnMokbObfFXaq/yit5uH0RP4Axgp"
        "ejlQwTOo2xzV31UN6X2+keXJS81LwV4POXvoPJkr9pHJCdplj7m7/PawFuP0Jjcu9sh/aW8Z01YZS9Ba7JzDjzhAS1ab0aFu"
        "ysPCIselfdFM2OKtOet2NzXIQNGsg2zQ2Kl5w0E9ejJp5BWhX6JqWV8176EqXobzEMMDGMD91h3D1VaUY+LPPJ/1xp+GgX/O"
        "rdlLdJhMEExayBT9yP7HveqvNl+Il7Mxvl+MlBktNVstigehBI8hgLP4B/S2eVn/Qj0gXReEvC+ZbD4MRrx9ToneJyukjYjk"
        "CH3aLrmcl4cHo9/SCtcn5PLX2jPGCes19AgQNIpmDUDokfW6cVJ7Vv5G5Li+dDy6Gx7yOZe3B+kOcqTIaSMr9L5T8vYFp5sP"
        "k8m8V+Cla+oB/Zx5GR3H38PZ4p/HMIiPW9Rs1TJlRoz5/Vklvt3c7a+5V+1/6cdkquiFSJUO2UvupP956MefZD08L/6kHNNu"
        "G451B/fDQLFPDBfwMpow7+lralmyhf35eNKIngq+8oadGk3IRrEzT16mut3trHurYUs0nfZyzAfzwXwwH8wH88F8MB/MB/PB"
        "fDAfzAfzwXwwH8wH88F8MB/MB/PBfDAfzAfzwXz8b3z8B6a7Zzo="
    ),
    "m4a.m4a": (
        "eNqVVQk4VP0aP4MhS6UxdvVJM2SnbyxjqYSyTdl31TAzZZuROdY2n3CRSVkGpcz1YWoky1CpSDHuSNFGpaSGUGStUDLfmalu"
        "+u597vPc//m/533f37v9/+97nucAAKBGAhOicBgbdQAQAQQ8lEqJhGgTAIiuiqRQYgEAiIiM3U8Aflmio9DrMwADBPvngv3q"
        "9Xd9K/A/lwi0sWA0PhySA8FwYU3R/5Lt83IM9v/XRREJIBXiasQIKrgsAsor9j0WVhtJCMVDgnok4e9335wEAHIMrzahor+f"
        "EBH9w0KlxJCXe3pAOsEBTyZEEAU+sMDIUDIJEmSpkb8kRRG+4WqEaCJp2YFkYqIj1L/JMHUqGBwByWFUkEpY5uMfGYXB/8e1"
        "YYDsj6NCy5RIJVCFY0tKSkJDRjGIK26V/3c3ObNwCIEjV3i/AcQhCSYiuDoVFLbp+2gEvRH7XkWUITgtdJKQZZUFBP/ON0K2"
        "xGU3hHDYFETQ5wTDQJQNUTGEI6lgCOVnDlELiKtQ90URBEmiKRER32vD+HxhxeB9UcBPy/KK+BgCKOiDXyQR/NGP9cuHAw00"
        "Gh8VFbF8QHqh374A1AWQQhEOAC8MFjbSBR9LMjU2MDMwNjKC1BWkaCIRACTuRUJOL0UE5hDIbIwV2kXUKwNDz+PWSDjjCbSJ"
        "alYjjnCxh7Lz0HD4k3Pdw3/w+TYoZMZJR3ENao5sehYqZRNKUkMtc4UDUyMX4Z9em3KuVC/ZSSP9srb2yg2rsJoXs8RyCDmY"
        "f5xldiqUvceuMjmm1bJQa30nuol1rirOwD8XZLW7KZjnwddEdSh7hzkC9FB2zYpipfkUO1XzoscKRtwkhaiJ+0EttTaLFNrn"
        "guS5gppPipiPPgozPgrvJ+u/Vt46Et56sJM8XBXOYu9kjW3Ov584J32/of960J2GFzGkBr+q7Y9CYsbJFoMnrg5WmrDuhbFx"
        "qi7l7vnOXvqenxeXPSx5T51SJ5RwHz6SCj2H0w6n+TeGvamkX4IYzwndgUa4oc21hUiAXn7bJX/Puk69us6lPTNL4Ys33/AN"
        "F44K9GWbg3SzF27ZGa1UyQXD1hSrjNfuR9ynE1Yrz+8tyT5kZMtdp6o1OCAlO7MrvWNBum3IivK67sjW6fWr1SCH3MV4W06z"
        "nhYve9XJaWZ6xnxnm5hV+OuZI9ZQBsX4vBKalactZwmtNViicnJ6D01y/mhbipUfj3cEPY1fLRf/tCT5EMK2vVlLi3cTOQV8"
        "ONfXuWkkqILIrTzwYI33WBmF/4T/fDIwLNyLSb/SzX+2dNQ94PiGMf4sf2LMsepAcc/ho0vZXz/2tF/toXq+f2CjZDr5dPWn"
        "t2UnTEdbFrfRJ2uYm2oKZ7vFbsyuO9g0aS0XtPqo04ZB5fm0XtYmd7e60837xg2xn7FLjQkf++Ly91kOaL8cPvv2MTMX28Vs"
        "LjHM+7iaaTlgEJm09srZBdxd0FVx++tad3nkgdw//8B96ZJ2cnKteuVEBrKaOlTMEV5mYqy9Ds/7ivw3Pq/SJNoR8b4oO9XC"
        "U63p/Y4d5fnb39Hu6bEw54ca8u1RfqEV7vbI0/YVobb2jLJcTFEYrbedhnIq63T4umfX4njMbnMn9Hl/WvTD0N+dV+ad2nbP"
        "zSBV49H+QrnZxYnZbbPsuC1bAvn0yy6uum7m9c569I7LuGI7Mi8jeB5W1hKtK66fkdPW4Uc4fTk49A1bEUcozCr3UB66WJhH"
        "IB4jJ555fct2XHNud8rVjFcwxMdC79MaNp7BBy5RT81NTOiGB3UWeGQ1HizoasDeEb/L/TrANxpW89a5gy65fpx2XXfHFob1"
        "9Vw7u84NIljlT+mvLpeRE5UKMg/W6pN96es6dBCS20JRiAkJMzebl9jHqO2be3gvvHUa8s9Y9NX6eVJPEfYdMFXq0ZLpYJPu"
        "ZDovVi+6+khJWbxiVBS7unrQ4PAoBoOpIiWdDjE4HMNruO8xxahgpzMENoI3S6oCg4R7jzJKGQzGxS8iyVXx/3oUr8EubOaG"
        "rL3aLjOCzZl+aFjTBapNZ4XIXpxzGIz1hkeE8Habrp0WaxnRmLdJUHxo+Lp4xNp7135Xu+p1oyFrl+6OYN9Kt7TEufYaZ4FT"
        "XdR+kXrdrfJv4tstWmU1tu0wF1vX2B+X5XLKbYuscdNHc+CDSRWG1JdyLXv+aDPPw7yoO2As7vcL1zu343RoKO7iScdmkfX/"
        "jP1Ngbq57kETvOc3ymz3mjHy3S/8+wmT78tPPRtS1wjaX3XSLuQCvbFa58kGxc4Uq0eP0/dyEteWPsmWzudsFM0bC5Kr/EAr"
        "0HkYs8gb2F3ObPMZZYIxGebiunlmDvnRnAj9MGbdgGnVWcu3rdk7vxiVBlZfwh+LVe7tZcVc5SisfBhQnVB+5zY+RlMtL4vk"
        "a1ZiWZ2IvrYg56K8/jbdoq5r2G/22skSq2od9LVFTbqeqOqJZ2krlUd8i0bpOiBdG/TtHTcqu33c0kJbtfTWNf12Y9IbmBoy"
        "y2/vCxGZC0ruzJQFet1p3+ZhpeZ6uuFQz844o9tnpLST1GfKR1VJKuJjkqkN2zITyTUhoUblQ12Z20dRZU/d9EzflnN7kbRR"
        "X7PTvj6Ne7lwZFM3pvZgKWeqVULGiNAKG/aET5rZ37glkXBt5bO+1puWvq5cjrhMiCWtNeWdI1cccb88MfjS1dtPBs0cc5bk"
        "kHMBSTAlkyowLUcJ+o2hHOUOm2bKJCs/3UIpgPlJWyRflq+QapEzmh6tCXYc4remGlgbq5/D7QT1SRcTeS6xMSe2IiS5fqrJ"
        "6LQbO3DPufOVTbL9TkVTdmGYvBX0cQRgTcrMF0vTBWMAawM/CV6zBH939dBm3ZmDTxRvRE+wb5Lm7+lGvmpamTN3gBOwX/tt"
        "hFffscNIMEvOfMdwteNjWxMipq1B78o+tk/ae/a7qYmRfA887uG9VDNnu7y+ekda7C5Uz4C1h88hL1Pki3pHXCUEsztosfYC"
        "yCSujY0XQvUOvc+scoUQR5gAbVqF8Ajr1jR5Zv3D81uwIAciJGjas2dAHhdkpg95/VmrI72GwS6WxvbrPfUAv1V5Tpj56eWM"
        "+RZolxpWiopHBZaloXUIKh849pCmOf5du6XxAGElB3KN2spdju22Quiv0ekgF4krG/ufr14neV1bqDUJNedYd6+cfFbm3F+9"
        "JkEe"
    ),
    "mp3.mp3": (
        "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"
    ),
    "mp4.mp4": (
        "eNqVFQk4lO32GwxZKo3JEvWXZshO/9hpQ9mm7FuphpnJOqOZz1rJL1xkUpZBKXP9mBpkGZSKFOOOFKWotKghFFkrlMz/zVS3"
        "6b/3uc9z3++c7+znvOec73k+AADUiGBsRDCVHA4AYoCAQrg5PAJjBADi6uFkchQAAGHhUUF44JcjPgq9PgMwQAA/D+xXr7/L"
        "24D/ecQgwIIUXCjE7wNDhTXF/0u2z6I62P9fF0XAg1SIqhHCqKBIBJRX4nssjBOOD8ZBzPpw/N9735IAAAoMzzahoBeED6P8"
        "sFDJkSRRT3dIxtvjSPgwgsAHFhEeTCJCjDw1/JekKPw3vRqeQiCKXEgukhK2/hsPw1DBgDCIj6eCVLyIDwlaFu4/2oYB8j+u"
        "Ch0TAhVPFa4tISEBDRklIKq0bfW/p8mZhUMaOHKZ1xtAEuJg0CoAZABIAQERH8E4qKBwdN/XJZiXxPfK4gxBB9DtAkVuI0D4"
        "d7oJssWJdA3pYVMQRgm6gzATwkJBXSoYSP6ZQ3w3RNdQD0XgBUko5LCw77VhfL6wYsChCOCnRbQiLhIPCmbjG04Af8xog+jC"
        "oCVTcBERYaJL0w3+9lWgLoFksnApOGGwcLjOuCiiiZG+qb6RoSEkLiNSCAQAkLoXDjm9FBOYAyGzkbnQLra+fF/wRewqKScc"
        "njZRxWrE4it6ybuPDoc+vtA9/Aefvx2FTDvtIKlOzZJPzUAlbUZJq6ulL7Nnqmcj/FJrki4U6yY6qqc2aGkt37jCXKMiQyIL"
        "n4X5x3lmp2LJe/MVxic0WxZqrO9QmlgXKqP1/bJBVrurolkOfFVEh4pXiANAD2ZXLytUnk+yVTUreKRoyE1QjJi4799Ss32R"
        "TPuclziXV/1JCfPRW3HGW/H9ZN3X8lvxoa1HOknDlaEs9m7W2Jbc+3FzsvfrX1z3v1P/PJJY71u582Fg5DjJYvDU1cFyY9a9"
        "EDZW1bnULdfJU8/j86LIw1rtoV3siBLCsfhk6DmWcizFrzHkTTn9MkR4jugONMIVbaYl1OzVzW277OdR26lb27l0YGYpdPHm"
        "G77BwnGBLAIcpKudEORnNJOlFwxak6zSXrvFu03HrlSZP1iUedTQhrtOVXNwQEZ+Zk9qx4Js25AV+XVt/LbpDSvVIIfsxRgb"
        "TrOuJi9zxelpZmrafGebhFXo65l4ayiDUkxOEc3Kw4azhNYcLFpzevoATXr+eFuSlS+PF4+exq1UiHlSlHgUYdPerKnJu4mc"
        "Aj5c6O/cPOJfRuCWH36wymushMx/zH82uS8k1JNJv9LNf7p03G3vyY1j/Fn+xJhD5eHC3mPHlzK/fuxtv9pL9Xj/YLuyyeST"
        "lZ/elpwyGW1Z3EGfrGZurs6f7Za4MbvuSNOktYL/yuOOGwdV5lP6WJvdXGvPNh8aNzD/bL7UGPuxPzr3kOWA1svh828fMbPN"
        "u5jNRQY5H1cyLQf0wxPWXjm/gL0LuijtfF3jthp5OPvPP7BfumQdHV0qXzmSgIymjjVmCE9TCdZB+2f9BX6bnlVqEGwJOB+U"
        "rWr+mdbUFw4dpbk739Hu6bIwF4fqc+1QvsFlbnbIs3ZlwTZ2jJJsTEEIra+dhnIs6bT/emDP4njkfjNH9EU/GqUn+Hen5Tln"
        "dtxz1U9WfxiUrzC7ODG7Y5YdvXXrPj69wdlFx9WszkmX3tGALbQl8dIC5mElLRQdSb20rLYOX/zZhoDgN2wlLD4/o9RdZagi"
        "PwdPOEGKO/f6ls24xtz+pKtpr2CIj/leZ9W3ewQcvkw9MzcxoRPq35nnntF4JK+r3vyO5F3u1wG+4bCal/YddNH1k7TrOru2"
        "MqyvZ9vadm4UM1f5lPqqoYQUp5yXfqRGj+RDX9ehjZDeEYxCTEiZum5/af4ItXNLL++5l3Z97jmL/hpfD+oZ/KHDJsq9mnId"
        "bOKddKfFqkUXbxkZi1eMskIXF3caHB7BYDDXyMimQgQOx/Dq77tPMcrYqQyBDe/FkinDIOFeo4xiBoNR8UUssTLmXw9j1Nn5"
        "zdzAtVfb5UbMs6Z7DKq7QLXpjED5ijn7wSgveFggb7/J2mmJlhH1+e2xSj0GrwtHrL32BLnYVq0bDVy7dHfE/K1sS0u0S59R"
        "BjjVRX0hVqezbfWbmHaLVnn1HbvMJNY1vojOcD7julXeqOmjGfDBuBJD7E+6ljl/vJnnblbQvXcs+vdL1zt3YrVpKO7iaYdm"
        "sQ3/jPpNkbql9kETvPc38mz3qjHS3S/8+7GT70vPPB1ar+4fVHnaNvASvbFK+/FGpc4kq4ePUg9y4tYWP86UzeVsEs8Z81co"
        "/0DL0+6JXOQN7C9ltnmPMsHINDNJnRxT+1wKJ0wvhFk7YFJ53vJta+buL4bF+6ou405EqfT1sSKvchSX9+ytii29cxsXqaGW"
        "k0H0MS2yrIpDX1tQcFbZcJtuUds17Dt77XSRVZU2+tqiBl1XXPXU05TlKiM+BaN0bZCuBfr0jRuW3D5paaGlWnzrml67EfEN"
        "TA2Z4XvwuZjcJWU3ZtICvfasT/OwcnMd3WCod3e04e1zMloJ62dKR1WJayTHpJPrd6THkaoDgw1Lh7rSd46iSp646pq8LeX2"
        "IWmjPqZnfbwbD3LhyKZuTM2RYs5Uq5ScIb4VNuwBnzS1u3FLKvba8qf9rTctfVy4HEm5QEtaa9I7B64k4n5pXMDlq7cfD5o6"
        "ZC0pIOf2JsCUjSvBlCxl6DeGclA4ZpIul6jyZCs5D+Yra5HYsLpMpkXBcHq0OsBhiN+arG9ttP4CdjeoR6yI4zlHRZ7ahpDm"
        "+qomolNu7MI+486XN8m/cCyYsg3B5CyjjyMAa2J6rkSKDhgJWOv7SvGapfj7q4a26Mwceax0gzLBvkmcv6cT/qppedbcYc7e"
        "IK23YZ79J44hwQwFs13DVQ6PbIwJmLZ63SuH2N4p79nvpiZGct1x2J57yaZOtjn9dQ60qD2o3gFrd++jnibI53UO2HJIze6g"
        "RdkJVMbRbWycUFVn3/fUKluo4ggToE0qEe4h3RrGT61/eH4LFuRABPpPe/QOrMb6m+pBXn/WaMuuYrALZc1f6D5xB79VeYaf"
        "+enlhPkWaJscUoyKQe0rSUFr49d84NhBksb4d+mW+gOElQLINWwrdT6x3wqht0q7g1QgqWLkd7FqnfR1LaHUJJScotw8s3JZ"
        "6XN/AYdFR3Y="
    ),
    "opus.ogg": (
        "eNrzT08PZmBigIKo4+f3guhJjt9jGYX9C0qLPVITUxgZLRgb7MAK/EHKGZCVMwJpla45noy2IOUhienFPEARn8SyNDNDPXM9"
        "QwMDkApZIE7NS85PSS2yBcolA+UMLUGSCjmZSflAjWCDWSQMEAaDHCW6nucnb66ZsamJqZmemYGZoYNHY+SavTv0vi7a5LdJ"
        "oFticezbheemaO78GGYT/+pUx6pnt3lnRM3k0ArbqOu+gWfhzLqP75rU/CdVCkxszer5eMUxcklx7vSFDyZaeL/J/7jS1Onj"
        "A+UDP5zetM3J8dKR6vkpbSy5x1pxXvPUnYJZ3BEPPGY/nba/aGaATvwHJom8yc93rJvw8IPD21TNYhPFM1enz/7P8ylBndna"
        "ctV5Uxa3+GvXE7UOCWof8pjxr27LbZePblxCAe0HbsR9X8zbMjNojpKTj2JAVLjXvZmPj746/4er9Iy73pzsszfjwpc4gLXc"
        "qeDP+jx7R3lQ4ntb5b3Bph9bP3TveHLvaeHnTal/m20j78vrOejU7bqvkFg5v++9YQJMU0bN50XOE+a0Zre3GFfpHeBXORe7"
        "WqThvMcmFrtmvma16tl7hD7OWM5xuH7NjwiQnq0qCQzrryjfmmshyXr+Y+HVL8FJVTs2PNy84fNV6eAZE5daSt6ymOJ2/KCa"
        "HUPnR2sb1gUwi7JFtt1/OS88747bnYyDXV3mroz1yo131fb86us74dgSu7fBKcIDCN9sFcuo5ILrWuLWzaK0VSTaO/na4yOc"
        "v15wWLhUcjn8ZDeqDam97JHV+Le9sCiSA6aa/YnM04MvMxrm/a5oXnm/8NAPbf11jrkCnLeKPu0Nc/8gv3eb0McETskX3d2/"
        "lZZdgeli6VKxvhC8X/9x1OuyS38Xy9f/SlhZs+zA+277Xwkuk6bLvgoo3SbwKngBzPtb5NfJ5c98teGr3S5N525vvlOF9reu"
        "hfsn2Bf2r7DMNJTkPnI1eFq09+J9jnJLFrrBbOEQtHZ6sfy5mqHjja59VxwuV+qWOJd/v6Ia8XrBTc+1m2732F0M0/v9PuGd"
        "x0x+i11s6c/2n7J+9LX6kqN9u0VsvmR5sN99nT0/PS9Z2sz+VsgXbKZceGOzqNjP5wsmnlwgZrWixODMwdMSdSm2WQD4FZ5X"
    ),
    "opus.webm": (
        "eNqTcr2/eL5TWyOj03cg/tTI4vS5kcOpqaU8NSnXqR3IbW1kkghuSGdkAAFWaUHf2SW7fHd3B69uEfVcmRa8pnEhhCcWsi4b"
        "yLvmu7sHyBMKOZwevKaJ0QHClQneDZRsYmV9AzGHIZKBVgDkqg1a1zc28zs5+Db0+CSWpZkZ6pnrGRoYhDuicF06OxwKFMCa"
        "QI5/ug7qtpjrjYzFRztmHGwJVmOMqJnTyKC0dU5zaV5KRyNDW5tjvH9AaHDYquZkvQVhu1tYjmxhaG5kejhxfiPj1g6H8w5g"
        "I5JSGgWSF032Lygt9khNTGFktGBssAPLgALmT3Hx/OQDDeknZroubnf1c/Z3cQ1yaUdxW3Hx9eQD3ckIV6SfWISseCpQcTJQ"
        "saElSLVCTmZSPtCu9BMLXRd3uIQGOYZ4+vu5tE82MLACIz0jUwsDMGCQd95W6mz3vJFh8cdGBoYGj8bINXt36H1dtMlvk0C3"
        "xOLYtwvPTdHc+THMJv7VqY5Vz27zzoiayaEVtlHXfQPPwpl1H981qflPqhSY2JrV8/GKY+SS4tzpCx9MtPB+k/9xpanTxwfK"
        "B344vWmbk+OlI9XzU9pYco+14rzmqTsFs7gjHize1cgg2uAx++m0/UUzA3TiPzBJ5E1+vmPdhIcfHN6mahabKJ65On32f55P"
        "CerM1parzpuyuMVfu56odUhQ+9Di7Y0Mmg0eM/7Vbbnt8tGNSyig/cCNuO+LeVtmBs1RcvJRDIgK97o38/HRV+f/cJWecdeb"
        "k332Zlz4EofFOxsZbCEa71TwZ32evaM8KPG9rfLeYNOPrR+6dzy597Tw86bUv822kffl9Rx06nbdV0isnN/33jBh8Y5GhkC4"
        "1oyaz4ucJ8xpzW5vMa7SO8Cvci52tUjDeY9NLHbNfM1q1bP3CH2csZzjcP2aHxEgS1PBOreqJDCsv6J8a66FJOv5j4VXvwQn"
        "Ve3Y8HDzhs9XpYNnTFxqKXnLYorb8YNqdgydH61tWBeAAqkSbmm2yLb7L+eF591xu5NxsKvL3JWxXrnxrtqeX319JxxbYvc2"
        "OEV4AOGbrWIZlVwLFm9qZOiF613i1s2itFUk2jv52uMjnL9ecFi4VHI5/GQ3qg2pveyR1fi3vbAokgNk30K4HvYnMk8Pvsxo"
        "mPe7onnl/cJDP7T11znmCnDeKvq0N8z9g/zebUIfEzglX3R3/1ZadmXxlkaGrXC9LF0q1heC9+s/jnpddunvYvn6Xwkra5Yd"
        "eN9t/yvBZdJ02VcBpdsEXgWDfXgSHjhb5NfJ5c98teGr3S5N525vvlOF9reuhfsn2Bf2r7DMNJTkPnI1eFq09+J9jnJLFrot"
        "3trIcBduI4egtdOL5c/VDB1vdO274nC5UrfEufz7FdWI1wtueq7ddLvH7mKY3u/3Ce8WnFl4pJHhI4PHTH6LXWzpz/afsn70"
        "tfqSo327RWy+ZHmw332dPT89L1nazP5WyBdsplx4Y7Oo2M/nCyaeXCBmtaLE4MzB0xJ1KbZZpYuaTdMfgIqzibv7NzcybO8C"
        "FpsfmxgPfmhkBgDSkD3e"
    ),
    "vorbis.ogg": (
        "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"
    ),
    "wav.wav": (
        "eNrt081PFGccB/BnZnZ2dt6ex4SkTbANiu0FE8pLLBLMsquVZJG0VgioXWyIlB5ADsbYtFnYXdjYtAcPFA61eqhsbTWt9aD0"
        "0CqwkSAx0JdELq1Y02rSJiTPM++7szPT+T/65MmTPM/ll9/3m3yOpbq6LtQBMJDsPzxy5tyuHQAAJjy5ePiYAIAFO0BPqrev"
        "Nvym3ux6K9Xb1aeG756h8yOvNze2NTY3NQEwPHRuKBFOAWCJHeW3hRapQVlRLbiAArSO6hEPM8qslI79zce5PFj0kFtwWq29"
        "RlZrJ8OYx7vxAl4k+3TFbLOvld+oBv4ycz4iCiNiRu5QZ+Ek0tA2GkcfwRfVo3Kr+Eu0PTLFLPrR6miZs7cMpM+TIq7FIj6L"
        "3yZfagPGe9Zd54jre0tggquLzsTuS0VlD2xDm8hDN9CfsKgChZHuCK/xeXYpYLwTlT/sK+Z3+k5Nx3HMhFfHO7Vv9cvm7/bx"
        "CvCWghzbyN8WgBTI8+oTeCOcs4na0B5YVO5Ln8XqohPcMgi8HveuM2INGFe1Y+RsuE8tnsdXCdK3DNYeLfPVe36e2R/5Odoi"
        "HpVfUD+E42EuHWXRHOxQJ+T3RUn4IFJiAv9w9Vp5v62a+/RFshD2w+PTuJ1ManuNFqvgQPeelwNx7i/+ndislFEisD7sOUA/"
        "IBuuqA1Kq7QtjPHLLAAJb65S42yYm3qHJpHuMFkr3sIuKehjZtF+qVKqZoMkSyIZYV18JOfVVXgZuegJ6kZJ+FAxpLXYyehP"
        "HMN0+p+6tnPJKhgr2hiZwhDX4Bl8gfyj3TLWrabyqjvpJ5kKNxf1YvUyUQZhGj1HNrqIvofvqtflL8RDwp0IyyaC6erT8rh9"
        "wEzrj8kabsAc7se7SFoDRmAecX6tZL0ECNiv+Vdip6Ve5ZmqolKYrIRU9EztU4alV2Pf8IBLgJz3W6XHARZjDGq7SX84pwGv"
        "4cckrR8wz9hPy9PVzoBhb0cOCZfE6/Ip9Sa8GO7zHA2iU5Ao9bIfm4u63EEm6z9wm8sb1i3jX+1jMhPmUnEej5IVbdr43LKc"
        "T9y4zzA/ciejD2K69FBJwu6wHxddQatwSn0kb4gZQYscZHNBqfpy5St7zCzoVbIV9szgFBZJh7apr5s1zmyl06M+qA/qg/qg"
        "PqgP6oP6oD6oD+qD+qA+qA/qg/qgPqgP6oP6oD6oD+qD+qA+qA/q4//j4z/XeXXR"
    ),
    "mulaw.pcm": (
        "eNrtz70KglAYxvFLOqal+ZGGSEgUBA4ODo6O3kG39B7NjzK1kIgIicDBwcGxsUsw9TY66zP8H37dIzkA+Kf7dy0yCNG85pRp"
        "gME/Fu1WmlFowi2tdxZi8KJLbcgshShWNupL5AEOs7e15CaImknbtjj6gIO0dDSeRogR19/7yQc4JI9OF8b0yn2ex7PbZyNN"
        "+/RctV/pkI6vzW4xnLGKWeURBhzllamwQ3qxa67xcJa+bHXeL1Np87mN6fPTXY1ngr4nDuIgDuIgDuL4Y8cP6MPXTQ=="
    ),
}


def _decode(name: str) -> bytes:
    return zlib.decompress(base64.b64decode(_ENCODED[name]))


_AAC = _decode("aac.aac")
_AIFF = _decode("aiff.aiff")
ALAW = _decode("alaw.pcm")
_FLAC = _decode("flac.flac")
L16 = _decode("l16.pcm")
_M4A = _decode("m4a.m4a")
_MP3 = _decode("mp3.mp3")
_MP4 = _decode("mp4.mp4")
OGG_OPUS = _decode("opus.ogg")
_WEBM = _decode("opus.webm")
OGG_UNSUPPORTED_STREAM = _decode("vorbis.ogg")
_WAV = _decode("wav.wav")
MULAW = _decode("mulaw.pcm")
OGG_CORRUPT = OGG_OPUS[:-1] + bytes([OGG_OPUS[-1] ^ 0x01])

# Current audio.py compatibility types, including their established aliases.
AUDIO_SAMPLES = {
    "audio/aac": _AAC,
    "audio/aiff": _AIFF,
    "audio/alaw": ALAW,
    "audio/flac": _FLAC,
    "audio/l16": L16,
    "audio/m4a": _M4A,
    "audio/mp3": _MP3,
    "audio/mp4": _MP4,
    "audio/mpeg": _MP3,
    "audio/ogg": OGG_OPUS,
    "audio/opus": OGG_OPUS,
    "audio/wav": _WAV,
    "audio/webm": _WEBM,
    "audio/mulaw": MULAW,
    "audio/x-m4a": _M4A,
    "audio/x-wav": _WAV,
}


def size_boundary_sample(size: int) -> bytes:
    """Return valid mono A-law bytes; use BOUNDARY_SAMPLE_MIME_TYPE as MIME.

    Every byte value is a valid A-law sample, so arbitrary lengths are valid
    mono input and can exercise exact download-size boundaries.
    """
    if size < 0:
        raise ValueError("size must be non-negative")
    return b"\xd5" * size


def queue_transcription(gemini_fake, language: str) -> str:
    """Queue one fixed transcript on the repository Gemini SDK fake."""
    try:
        text = TRANSCRIPTIONS[language]
    except KeyError as exc:
        raise ValueError(f"unknown synthetic transcription: {language}") from exc
    gemini_fake.queue("generate_content", response=SimpleNamespace(text=text))
    return text
