; Installateur Windows de Fatigue Guard (Inno Setup 7).
;
; Construit par packaging/build.ps1 à partir de dist/FatigueGuard/ (PyInstaller).
; Installation par utilisateur par défaut : aucun droit administrateur requis,
; l'assistant propose aussi l'installation pour tous les utilisateurs.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "Fatigue Guard"
#define AppExe "FatigueGuard.exe"
#define CliExe "fatigue-guard.exe"
#define AppURL "https://github.com/Philippe-Coder/D-tection-de-Fatigue-par-Vision-par-Ordinateur"
#define Assets "..\build\assets"

[Setup]
AppId={{52D6FAC8-33C9-4A77-A2F6-961F7C507B17}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Philippe-Coder
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
AppCopyright=Licence MIT
VersionInfoVersion={#AppVersion}
VersionInfoDescription=Installation de {#AppName}

DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
SetupArchitecture=x64
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=no

; Suit le thème clair/sombre de Windows. Les mêmes images servent dans les deux
; modes (logo transparent, bandeau sombre) : le compilateur ne les stocke qu'une fois.
#define LargeImages Assets + "\wizard_large_164.bmp," + Assets + "\wizard_large_246.bmp," + Assets + "\wizard_large_328.bmp"
#define SmallImages Assets + "\wizard_small_55.png," + Assets + "\wizard_small_83.png," + Assets + "\wizard_small_110.png," + Assets + "\wizard_small_138.png"
WizardStyle=modern dynamic
WizardImageFile={#LargeImages}
WizardImageFileDynamicDark={#LargeImages}
WizardSmallImageFile={#SmallImages}
WizardSmallImageFileDynamicDark={#SmallImages}
SetupIconFile={#Assets}\fatigue_guard.ico
LicenseFile=..\LICENSE
ShowLanguageDialog=auto

UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}

OutputDir=..\dist
OutputBaseFilename=FatigueGuard-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes

[Languages]
Name: "french"; MessagesFile: "compiler:Languages\French.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
french.TaskStartup=Démarrer Fatigue Guard à l'ouverture de session Windows
french.TaskPath=Ajouter la commande « fatigue-guard » au terminal (PATH)
french.GroupStartup=Démarrage :
french.GroupTerminal=Terminal :
french.ClosingApp=Fermeture de Fatigue Guard…
french.DeleteData=Supprimer aussi vos réglages et votre historique ?%n%n%1%n%nChoisissez Non pour les conserver en vue d'une réinstallation.
english.TaskStartup=Start Fatigue Guard when I sign in to Windows
english.TaskPath=Add the "fatigue-guard" command to the terminal (PATH)
english.GroupStartup=Startup:
english.GroupTerminal=Terminal:
english.ClosingApp=Closing Fatigue Guard…
english.DeleteData=Also delete your settings and history?%n%n%1%n%nChoose No to keep them for a future reinstall.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "startup"; Description: "{cm:TaskStartup}"; GroupDescription: "{cm:GroupStartup}"; Flags: unchecked
Name: "addtopath"; Description: "{cm:TaskPath}"; GroupDescription: "{cm:GroupTerminal}"

[InstallDelete]
; Les bibliothèques changent d'une version à l'autre : on repart d'un dossier propre.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\FatigueGuard\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "PhilippeCoder.FatigueGuard"; Comment: "Détection de fatigue et de distraction"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; AppUserModelID: "PhilippeCoder.FatigueGuard"; Tasks: desktopicon

[Run]
; Le démarrage automatique est enregistré par l'application elle-même, pour
; que la commande soit identique à celle de l'interrupteur des réglages.
Filename: "{app}\{#CliExe}"; Parameters: "autostart on --profile bureau"; Tasks: startup; Flags: runhidden waituntilterminated runasoriginaluser
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent runasoriginaluser

[Code]
const
  RunKey = 'Software\Microsoft\Windows\CurrentVersion\Run';
  RunValue = 'FatigueGuard';
  StatusURL = 'http://127.0.0.1:8765/status';
  QuitURL = 'http://127.0.0.1:8765/quit';

{ ---------------------------------------------------------------- application ouverte }

function AppResponds(): Boolean;
var
  Http: Variant;
begin
  Result := False;
  try
    Http := CreateOleObject('WinHttp.WinHttpRequest.5.1');
    Http.SetTimeouts(500, 500, 500, 1000);
    Http.Open('GET', StatusURL, False);
    Http.Send('');
    Result := (Http.Status = 200) and (Pos('fatigue-guard', Http.ResponseText) > 0);
  except
    Result := False;
  end;
end;

{ Ferme proprement l'instance ouverte (caméra libérée, session enregistrée)
  via son serveur local, quelle que soit sa version ou son emplacement. }
procedure CloseRunningApp();
var
  Http: Variant;
  I: Integer;
begin
  if not AppResponds() then
    Exit;
  Log('Fatigue Guard est ouvert : demande de fermeture.');
  try
    Http := CreateOleObject('WinHttp.WinHttpRequest.5.1');
    Http.SetTimeouts(500, 500, 1000, 2000);
    Http.Open('POST', QuitURL, False);
    Http.SetRequestHeader('X-Fatigue-Guard', '1');
    Http.Send('');
  except
    Log('Demande de fermeture refusée : ' + GetExceptionMessage);
  end;
  for I := 1 to 40 do
  begin
    if not AppResponds() then
    begin
      Sleep(500);  { laisse le processus se terminer après l'arrêt du serveur }
      Exit;
    end;
    Sleep(250);
  end;
  Log('Fatigue Guard ne s''est pas fermé à temps.');
end;

{ ---------------------------------------------------------------- PATH }

function EnvRoot(): Integer;
begin
  if IsAdminInstallMode() then
    Result := HKEY_LOCAL_MACHINE
  else
    Result := HKEY_CURRENT_USER;
end;

function EnvKey(): String;
begin
  if IsAdminInstallMode() then
    Result := 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'
  else
    Result := 'Environment';
end;

function SamePath(A, B: String): Boolean;
begin
  Result := CompareText(RemoveBackslashUnlessRoot(Trim(A)),
                        RemoveBackslashUnlessRoot(Trim(B))) = 0;
end;

{ Reconstruit PATH sans le dossier donné ; Found indique s'il y figurait. }
function PathWithout(Paths, Dir: String; var Found: Boolean): String;
var
  Item: String;
  P: Integer;
begin
  Result := '';
  Found := False;
  Paths := Paths + ';';
  while Paths <> '' do
  begin
    P := Pos(';', Paths);
    Item := Copy(Paths, 1, P - 1);
    Delete(Paths, 1, P);
    if Trim(Item) = '' then
      Continue;
    if SamePath(Item, Dir) then
      Found := True
    else if Result = '' then
      Result := Item
    else
      Result := Result + ';' + Item;
  end;
end;

procedure AddToPath(Dir: String);
var
  Paths: String;
  Found: Boolean;
begin
  if not RegQueryStringValue(EnvRoot(), EnvKey(), 'Path', Paths) then
    Paths := '';
  PathWithout(Paths, Dir, Found);
  if Found then
    Exit;
  if (Paths <> '') and (Paths[Length(Paths)] <> ';') then
    Paths := Paths + ';';
  RegWriteExpandStringValue(EnvRoot(), EnvKey(), 'Path', Paths + Dir);
  Log('Ajouté au PATH : ' + Dir);
end;

procedure RemoveFromPath(Dir: String);
var
  Paths, Cleaned: String;
  Found: Boolean;
begin
  if not RegQueryStringValue(EnvRoot(), EnvKey(), 'Path', Paths) then
    Exit;
  Cleaned := PathWithout(Paths, Dir, Found);
  if Found then
  begin
    RegWriteExpandStringValue(EnvRoot(), EnvKey(), 'Path', Cleaned);
    Log('Retiré du PATH : ' + Dir);
  end;
end;

{ ---------------------------------------------------------------- installation }

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  WizardForm.PreparingLabel.Caption := CustomMessage('ClosingApp');
  CloseRunningApp();
  Result := '';
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    if WizardIsTaskSelected('addtopath') then
      AddToPath(ExpandConstant('{app}'))
    else
      RemoveFromPath(ExpandConstant('{app}'));
  end;
end;

{ ---------------------------------------------------------------- désinstallation }

function InitializeUninstall(): Boolean;
begin
  CloseRunningApp();
  Result := True;
end;

procedure RemoveStartupEntry();
var
  Command: String;
begin
  { Uniquement si l'entrée lance cette installation (pas une version de développement). }
  if RegQueryStringValue(HKEY_CURRENT_USER, RunKey, RunValue, Command) and
     (Pos(Lowercase(ExpandConstant('{app}')), Lowercase(Command)) > 0) then
    RegDeleteValue(HKEY_CURRENT_USER, RunKey, RunValue);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep = usUninstall then
  begin
    RemoveStartupEntry();
    RemoveFromPath(ExpandConstant('{app}'));
  end
  else if CurUninstallStep = usPostUninstall then
  begin
    DataDir := ExpandConstant('{%USERPROFILE}') + '\.fatigue_guard';
    if (not UninstallSilent()) and DirExists(DataDir) and
       (MsgBox(FmtMessage(CustomMessage('DeleteData'), [DataDir]), mbConfirmation,
               MB_YESNO or MB_DEFBUTTON2) = IDYES) then
      DelTree(DataDir, True, True, True);
  end;
end;
