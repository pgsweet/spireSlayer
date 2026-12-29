"""Compile the two-room diagnostic from a pinned export. Never start Godot or a worker."""

import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.training.divine import REVISION
from tests.check_divine_catalog import RUNS, VENDOR


ROOT = RUNS.parent
CAMPAIGN_PIN = "22900C3B5F8353B24D999810E7492615C8BF560EC2C84A1EBB0B69C7C0AFBBC7"
PRE_RECOVERY_HOSTS = {"overgrowth": "9176811988694BBC12FB73812F950495F162F6345F558A1309AB499EB05637B7",
                      "underdocks": "42F1FBC5F42DB987E0B63F320F40211BE209F2AABCBD6D9092A829EB427E6C1B"}
PUNCH_PIN = "E53D44FBE61CE67C2F1C9EBAEDABAC2C24410028BCCA616E0649FBCD4B0C732A"
PRE_TRIAL_HOSTS = {"overgrowth": "4CD4D04303D1EBA84D9DC91B4D549C94D3D8894E13C1FDF9D9B79EE3AF22F4B5",
                   "underdocks": "9D267C6540661CAF34D8ECDFCE523B2E787273A1E3A40254B8CD1E4450301DB1"}
TRIAL_HOSTS = {"overgrowth": "7280DD3352484EB9FE724203A6F579C6F38A8BAC507FEAEA58E79FA4E77F9F21",
               "underdocks": "67A53ABAE041FF41EE2A084EA14B09AD599BEA0EEE42980820E8DFC62B925926"}
THORNS_HOSTS = {"overgrowth": "7B1295A05512E69ED2AD41728EEFD919E51AC1715D5DFA2B8F35BAB40A74A7A3",
                "underdocks": "E8BF3AAF88B4E54A1E96E952F2684538B90E88468D0C962675AEC0D7737B693C"}
RETURNING_PLAYER_PIN = "3A5B4743DE7463CAD5209F3CFA6DDB5CCF473EE7EA4B1BF10065E6BBD249BBC2"
OPENING_HOSTS = {"overgrowth": RETURNING_PLAYER_PIN,
                 "underdocks": "28397C8007A422A5DA380E01546B6B69EC5D45B8A28078E4E33BCFD38F30BA44"}
UNDERDOCKS_PIN = "14DB67695B9889AB3133C8E95668540494B629F6F42965097FFD9F438D89F3BE"
RETURNING_HOSTS = {"overgrowth": RETURNING_PLAYER_PIN, "underdocks": UNDERDOCKS_PIN}
PRE_PROFILE_CAMPAIGN = "DCF0687FDA6F8CC8433D243835313596489C4E59040E5CF8BFE70C6A727F79BE"
PRE_GROUP_CAMPAIGN = "D0342637478CFFAABC1FF8F7A41A5907C90ABBF9CCAA517574E5CAE12A510595"
PRE_ACTION_CAMPAIGN = "2F8AAF650ED3795255C78306973A241939650B9C69ED2271669B03545ADECAEF"
PRE_COMBAT_CAMPAIGN = "61FBB6DE7A569A2F53814A090ACB1E4C0608F4894780839CA65AF88EA5B06A8E"
ACT_PIN = "F0F42B8B028131E0B588A0DEC6E3F6525289CE1E658C3EE384185DD317FA43DF"
PRE_FAST_ACT = "3A1817F2C0A050D43B7C59F05C03FB274819DB3E936B58B7412D30E4506DA91C"
# Historical metadata only. Never use these to accept a worker build.
PRE_CONTEXT_ACT = "499E05603C53928EA4220A93F953DE46E8BFA5D014B7A374024C2482E6E6DD16"
PRE_CONTEXT_CAMPAIGN = "0A705B00A58FABD58D8FFE888691A576D27DE2E7D9C8D6E70E1ACC6EFD84FCCA"
PRE_ENCOUNTERS_CAMPAIGN = "C4CC37272DA150C785B4B0482CD1FF864B31F5EAB29FA0DFA4315B6612F058A8"
PRE_FAST_CAMPAIGN = "BDCCBDE40FF3EBBD9A8961E912B8EB214FD2B528CA10A8214AC5167942CA0DFE"
PRE_PPO_MAPS_CAMPAIGN = "FC9CE7A7D4D0DBAC5E4012274EBC50DC03D78CEB6EA9F6D424D7158E4004EC1B"
PRE_TEST_SUBJECT_CAMPAIGN = "94C81F7E5F4F831DB4F9368E6CBB6CF27FD8E4250893CD3D163EE4CFFF636B3D"
PRE_CRUSHER_CAMPAIGN = "13DA857D009FE1DB1ED3EE18D002446C8C7BD36FB5A5098EBFB0A3BBC2E33273"
PRE_LANTERN_CAMPAIGN = "298321698E29C231DC74613D6F036E6039BCB96A81596B1C061635A4D8BAE742"
PRE_EVENTS_CAMPAIGN = "EF9B5FB4D4D00D0C5779DD24F03604C86BA095678E2CE72FB0E942D27E8918CB"
PRE_EVENTS_ACT = "513C2B04CA21C0D7C977A5447FE8EE665B61B7A68C2C8C1550F8CC12D84AFA32"
PRE_COMPACT_CAMPAIGN = "20AE6226741E93C909DFFAB05D904BBBDA573DE50BAA5F6D32E0B57A7A5D89DC"
PRE_COMPACT_ACT = "3262847894ABC955A11B36E501BDEF3F70CE14BE3EDB10F0DA24152DCF365DDA"
PINS = {
    "Core/PersistentNativeCombatEnvironment.cs":
        "1043393789A95779ADA2D3B6B009438B550B761A66B59852C264C2BF0D44EA0E",
    "GodotHost/Main.cs":
        "5FA6E2E56357A03BB24CCBF68B0B5F51E5F37F96717B60A0F786A1EB6BA5B4D5",
    "Protocol/Messages.cs":
        "0FB937F7499E70204AA14F557117E365B89A157E4F8590D27C6F497F079C2B0A",
    "Core/DeathProbe.cs":
        "62A4513F725AE1D31695B52F54B6C0B3DA8B627193F54B183EB2BC67C5598062",
}


def verify_sources(directory, *, act=False, campaign=False, returning_area=None):
    if returning_area is not None and (not campaign or returning_area not in RETURNING_HOSTS):
        raise ValueError("Expected a supported returning-player campaign area")
    if campaign and not act:
        raise ValueError("Campaign requires the Act host")
    pins = dict(PINS)
    if campaign:
        pins["Core/DeathProbe.cs"] = "353AD84809454B3A92A5E0D380B7442D6C3C1CF8B83753BA8922A65E546D016B"
    if returning_area == "underdocks":
        pins["Core/DeathProbe.cs"] = "0D67CD4998913283A620D98220705B4E529AA1FBB3CCA8E4547DF0C4A361CA3E"
    if act:
        pins["Core/ReflectionTools.cs"] = ("82E7E66AEAB8A41F9D9F81A21380D2CC7C529CF6C7DBAD04B18E8972F2E82262"
                                           if campaign else
                                           "7131D2F480928E5D0C35C45ECC11E0CFE13D69B994980A8CCE60B6C8E8ADA8A5")
    for name, expected in pins.items():
        if act and name == "Core/PersistentNativeCombatEnvironment.cs":
            expected = CAMPAIGN_PIN if campaign else ACT_PIN
            if returning_area:
                expected = RETURNING_HOSTS[returning_area]
        if act and name == "GodotHost/Main.cs":
            expected = ("DA4AC41450BF3BE32531339459CFA72200BAE3C6935C535AA383702682F319D6" if campaign else
                        "60F3A172DF84A2EAFB95F388993F06E2D97CAF782EFF70D6A708D95F3CC28E64")
        path = directory / "src" / f"Sts2.NativeSim.{name}"
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest().upper() != expected:
            raise ValueError(f"Unreviewed linked diagnostic source: {name} {hashlib.sha256(data).hexdigest().upper()}")


def build(directory, *, act=False, campaign=False, returning_area=None):
    if returning_area is not None and (not campaign or returning_area not in RETURNING_HOSTS):
        raise ValueError("Expected a supported returning-player campaign area")
    if campaign and not act:
        raise ValueError("Campaign requires the Act host")
    archive = directory / "sources.zip"
    subprocess.run(["git", "archive", "--format=zip", f"--output={archive}", REVISION,
                    "LICENSE", "NOTICE.md", ".gitattributes", "global.json", "Directory.Build.props",
                    "src/Sts2.NativeSim.Core", "src/Sts2.NativeSim.GodotHost",
                    "src/Sts2.NativeSim.Protocol"], cwd=VENDOR, check=True)
    with ZipFile(archive) as files:
        files.extractall(directory)
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    for name in ("startup", "battle", "linked"):
        subprocess.run(["git", "apply", ROOT / "patches" / f"divine-{name}.patch"],
                       cwd=directory, check=True)
    # Normalize Windows checkouts before applying the campaign-only probe patch.
    probe = (ROOT / "tools/defeat-probe/DeathProbe.cs").read_bytes().replace(b"\r\n", b"\n")
    (directory / "src/Sts2.NativeSim.Core/DeathProbe.cs").write_bytes(probe)
    verify_sources(directory)
    if act:
        subprocess.run(["git", "apply", ROOT / "patches/divine-act.patch"], cwd=directory, check=True)
        subprocess.run(["git", "apply", ROOT / "patches/divine-transport.patch"], cwd=directory, check=True)
        core = directory / "src/Sts2.NativeSim.Core/PersistentNativeCombatEnvironment.cs"
        if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PRE_FAST_ACT:
            raise ValueError("Changed intermediate Act source")
        if not campaign:
            subprocess.run(["git", "apply", ROOT / "patches/divine-act-speed.patch"], cwd=directory, check=True)
    if campaign:
        subprocess.run(["git", "apply", ROOT / "patches/divine-campaign.patch"], cwd=directory, check=True)
        subprocess.run(["git", "apply", ROOT / "patches/divine-campaign-speed.patch"], cwd=directory, check=True)
        subprocess.run(["git", "apply", ROOT / "patches/divine-campaign-encounters.patch"], cwd=directory, check=True)
    if act:
        prior = PRE_CONTEXT_CAMPAIGN if campaign else PRE_CONTEXT_ACT
        if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != prior:
            raise ValueError("Changed intermediate menu source")
        subprocess.run(["git", "apply", ROOT / "patches/divine-visible-context.patch"], cwd=directory, check=True)
        if campaign:
            if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PRE_COMBAT_CAMPAIGN:
                raise ValueError("Changed intermediate campaign source")
            subprocess.run(["git", "apply", ROOT / "patches/divine-combat-maps.patch"], cwd=directory, check=True)
            if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PRE_ACTION_CAMPAIGN:
                raise ValueError("Changed intermediate V7 campaign source")
            subprocess.run(["git", "apply", ROOT / "patches/divine-action-maps.patch"], cwd=directory, check=True)
            if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PRE_GROUP_CAMPAIGN:
                raise ValueError("Changed intermediate V8 campaign source")
            subprocess.run(["git", "apply", ROOT / "patches/divine-group-maps.patch"], cwd=directory, check=True)
            if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PRE_PROFILE_CAMPAIGN:
                raise ValueError("Changed intermediate grouped campaign source")
            subprocess.run(["git", "apply", ROOT / "patches/divine-campaign-profile.patch"], cwd=directory, check=True)
            subprocess.run(["git", "apply", ROOT / "patches/divine-campaign-dispatch.patch"], cwd=directory, check=True)
        verify_sources(directory, act=True, campaign=campaign)
        if returning_area:
            subprocess.run(["git", "apply", ROOT / "patches/divine-returning-player.patch"], cwd=directory, check=True)
            if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PRE_RECOVERY_HOSTS["overgrowth"]:
                raise ValueError("Changed intermediate Overgrowth source")
            if returning_area == "underdocks":
                subprocess.run(["git", "apply", ROOT / "patches/divine-underdocks.patch"], cwd=directory, check=True)
                death = core.with_name("DeathProbe.cs")
                if (hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()
                        != PRE_RECOVERY_HOSTS["underdocks"] or
                        hashlib.sha256(death.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()
                        != "BFD3D9CA5B23CDFDF8861D0B190F77B887B7EA15243BE438E980447481A7E79F"):
                    raise ValueError("Changed intermediate Underdocks source")
                for patch in ("punch-off", "recovery"):
                    subprocess.run(["git", "apply", ROOT / "patches" / f"divine-{patch}.patch"],
                                   cwd=directory, check=True)
                if hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper() != PUNCH_PIN:
                    raise ValueError("Changed intermediate Punch Off source")
            subprocess.run(["git", "apply", ROOT / "patches/divine-reward-continuation.patch"],
                           cwd=directory, check=True)
            for patch, prior_hosts in (("trial-confirmation", PRE_TRIAL_HOSTS), ("thorns", TRIAL_HOSTS),
                                       ("opening-defeat", THORNS_HOSTS)):
                digest = hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()
                if digest != prior_hosts[returning_area]:
                    raise ValueError(f"Changed intermediate returning-player source before {patch}")
                subprocess.run(["git", "apply", ROOT / "patches" / f"divine-{patch}.patch"],
                               cwd=directory, check=True)
            if returning_area == "underdocks":
                if (hashlib.sha256(core.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()
                        != OPENING_HOSTS[returning_area] or
                        hashlib.sha256(death.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()
                        != "E0C74AECA20E6F9BE1206F9D5B10250EEB7375C6A0560ED813B8D2208B0D49AF"):
                    raise ValueError("Changed intermediate Giant reset source")
                subprocess.run(["git", "apply", ROOT / "patches/divine-giant-reset.patch"], cwd=directory, check=True)
            verify_sources(directory, act=True, campaign=True, returning_area=returning_area)
    project = "src/Sts2.NativeSim.GodotHost/Sts2.NativeSim.GodotHost.csproj"
    subprocess.run(["dotnet", "build", project, "-c", "Debug", "-m:1",
                    "-p:UseSharedCompilation=false", "-p:Optimize=true"], cwd=directory, check=True, timeout=120)


if __name__ == "__main__":
    with TemporaryDirectory(dir=RUNS, prefix="linked-") as temp:
        build(Path(temp))
    print("Linked source pins and build passed. No worker launched.")
