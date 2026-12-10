; All-in-One Windows Installer for TitlePlotter
[Setup]
AppId={{7B4F0F21-8E11-4E53-9A7D-2F6C5D3B8A11}}
AppName=Philippine Land Title Plotter (AI Scanner)
AppVersion=1.0.0
DefaultDirName={autopf}\TitlePlotter
DefaultGroupName=Land Title Plotter
OutputDir=C:\Users\Timothy John Asada\Documents\projects\title-to-autocad\installer_output
OutputBaseFilename=TitlePlotter_Setup_Slim
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
Compression=lzma2/fast
SolidCompression=no
WizardStyle=modern
DiskSpanning=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &Desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "C:\Users\Timothy John Asada\Documents\projects\title-to-autocad\dist\TitlePlotter\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Land Title Plotter"; Filename: "{app}\TitlePlotter.exe"
Name: "{group}\Uninstall Land Title Plotter"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Land Title Plotter"; Filename: "{app}\TitlePlotter.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\TitlePlotter.exe"; Description: "Launch Land Title Plotter now"; Flags: nowait postinstall skipifsilent
