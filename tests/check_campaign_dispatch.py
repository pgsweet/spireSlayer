"""Exercise the pinned campaign readers on fake .NET types. No worker or game."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from tests.check_linked_build import RUNS, build


def main():
    with TemporaryDirectory(dir=RUNS) as tmp:
        folder = Path(tmp)
        build(folder, act=True, campaign=True)
        probe = folder / "readers"
        probe.mkdir()
        shutil.copyfile(folder / "src/Sts2.NativeSim.Core/ReflectionTools.cs", probe / "ReflectionTools.cs")
        (probe / "Readers.csproj").write_text("""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net9.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <ImplicitUsings>enable</ImplicitUsings>
    <Nullable>enable</Nullable>
  </PropertyGroup>
</Project>""")
        shutil.copyfile(Path(__file__).with_name("CampaignReaders.cs"), probe / "Program.cs")
        subprocess.run(["dotnet", "run", "--project", "Readers.csproj"], cwd=probe, check=True, timeout=90)


if __name__ == "__main__":
    main()
