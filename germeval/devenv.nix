# devenv-Umgebung für den Runner-Executor "act-devenv": Python und uv
# kommen aus devenv, nicht vom Rechner, auf dem der Runner läuft.
{ pkgs, ... }:

{
  languages.python = {
    enable = true;
    uv.enable = true;
  };

  # uv soll das Python aus devenv nehmen und keines herunterladen.
  env.UV_PYTHON_DOWNLOADS = "never";
}
