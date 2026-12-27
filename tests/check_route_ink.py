"""Opt-in Godot test of pilot keys and map overlay. No game, simulator or screenshots."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from tests.check_divine_catalog import ENGINE, RUNS, worker_env


def main():
    engine = RUNS / ENGINE / f"{ENGINE}_console.exe"
    with TemporaryDirectory(dir=RUNS, prefix="route-ink-") as folder:
        root = Path(folder)
        shutil.copy(RUNS.parent / "live/RouteInk.cs", root)
        shutil.copy(RUNS.parent / "live/PilotKeys.cs", root)
        shutil.copy(Path(__file__).with_name("RouteInkCheck.cs"), root)
        (root / "NuGet.Config").write_text(f"""<configuration><packageSources>
<clear/><add key="local" value="../{ENGINE}/GodotSharp/Tools/nupkgs"/>
</packageSources></configuration>""")
        (root / "RouteInkCheck.csproj").write_text("""<Project Sdk="Godot.NET.Sdk/4.5.1">
<PropertyGroup><TargetFramework>net9.0</TargetFramework><Nullable>enable</Nullable>
<ImplicitUsings>enable</ImplicitUsings><EnableDynamicLoading>true</EnableDynamicLoading>
</PropertyGroup></Project>""")
        (root / "project.godot").write_text("""config_version=5
[application]
config/name="RouteInkCheck"
run/main_scene="res://Root.tscn"
[dotnet]
project/assembly_name="RouteInkCheck"
""")
        (root / "Root.tscn").write_text("""[gd_scene load_steps=2 format=3]
[ext_resource type="Script" path="res://RouteInkCheck.cs" id="1"]
[node name="Root" type="Node"]
script = ExtResource("1")
""")
        build_env = dict(os.environ, DOTNET_GENERATE_ASPNET_CERTIFICATE="false",
                         NUGET_PACKAGES=str(RUNS / "godot-packages"))
        subprocess.run(["dotnet", "build", "--configfile", "NuGet.Config", "-p:UseSharedCompilation=false"],
                       cwd=root, env=build_env, check=True, timeout=60)
        result = subprocess.run([engine, "--headless", "--path", root, "--quit-after", "60"],
                                cwd=root, env=worker_env(folder), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", timeout=30)
        print(result.stdout)
        result.check_returncode()
        checks = {"Route centers aligned", "Pilot hotkeys verified"}
        if not checks.issubset(result.stdout.splitlines()) or "ERROR:" in result.stdout:
            raise RuntimeError("Godot did not verify pilot keys and map overlay")


if __name__ == "__main__":
    main()
