#requires -Version 7.0
using namespace System.Reflection.Metadata
using namespace System.Reflection.PortableExecutable

# Offline diagnostic for Divine 7cb7159. Never load the assembly or start a host.
param([Parameter(Mandatory)][string] $Dll)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$combat = 'MegaCrit.Sts2.Core.Combat'
# Same DLL as the startup-only pin in check_divine_catalog.py.
$reviewed = '3FB1FA1BF0249087B706A5D0F062A60579E2F5B08DF4EE477DDD6F2607F654D5'

# BlobReader is a struct. Read all remaining types on the same cursor.
function Read-SignatureTypes([MetadataReader] $metadata, [BlobReader] $blob, [int] $count) {
    for ($i = 0; $i -lt $count; $i++) {
        $code = $blob.ReadSignatureTypeCode()
        if ($code -ne 'TypeHandle') {
            $code.ToString()
            continue
        }
        $handle = $blob.ReadTypeHandle()
        switch ($handle.Kind) {
            TypeDefinition { $type = $metadata.GetTypeDefinition([TypeDefinitionHandle] $handle) }
            TypeReference  { $type = $metadata.GetTypeReference([TypeReferenceHandle] $handle) }
            default { throw "Unsupported type handle: $($handle.Kind)" }
        }
        $metadata.GetString($type.Namespace) + '.' + $metadata.GetString($type.Name)
    }
    if ($blob.RemainingBytes) { throw 'Unsupported signature encoding' }
}

function Get-CombatSignature([MetadataReader] $metadata) {
    $managers = @(foreach ($handle in $metadata.TypeDefinitions) {
        $type = $metadata.GetTypeDefinition($handle)
        if ($metadata.GetString($type.Name) -ceq 'CombatManager' -and
            $metadata.GetString($type.Namespace) -ceq $combat) { $type }
    })
    if ($managers.Count -ne 1) { throw "Expected one $combat.CombatManager" }
    $manager = $managers[0]
    foreach ($handle in $manager.GetFields()) {
        $field = $metadata.GetFieldDefinition($handle)
        $name = $metadata.GetString($field.Name)
        if ($name -cnotin '_state', '_turnState', 'IsInProgress') { continue }
        $blob = $metadata.GetBlobReader($field.Signature)
        if ($blob.ReadSignatureHeader().Kind -ne 'Field') { throw "Invalid field: $name" }
        "$name : $(Read-SignatureTypes $metadata $blob 1)"
    }
    foreach ($handle in $manager.GetProperties()) {
        $property = $metadata.GetPropertyDefinition($handle)
        $name = $metadata.GetString($property.Name)
        if ($name -cnotin '_state', 'IsInProgress') { continue }
        $accessors = $property.GetAccessors()
        $blob = $metadata.GetBlobReader($property.Signature)
        if ($blob.ReadSignatureHeader().Kind -ne 'Property' -or
            $blob.ReadCompressedInteger() -ne 0) { throw "Unexpected property: $name" }
        "$name : $(Read-SignatureTypes $metadata $blob 1) getter=$(!$accessors.Getter.IsNil) setter=$(!$accessors.Setter.IsNil)"
    }
    foreach ($handle in $manager.GetMethods()) {
        $method = $metadata.GetMethodDefinition($handle)
        $name = $metadata.GetString($method.Name)
        if ($name -cnotin 'SetUpCombat', 'SwitchFromPlayerToEnemySide') { continue }
        $blob = $metadata.GetBlobReader($method.Signature)
        $header = $blob.ReadSignatureHeader()
        if (!$header.IsInstance -or $header.IsGeneric -or $blob.ReadCompressedInteger() -ne 1) {
            throw "Unexpected overload: $name"
        }
        $result, $argument = Read-SignatureTypes $metadata $blob 2
        "$name($argument) : $result"
    }
}

Write-Output 'Metadata only. No result authorizes reset, stepping or gameplay.'
try {
    $file = [IO.File]::OpenRead((Get-Item -LiteralPath $Dll).FullName)
    try {
        $hash = (Get-FileHash -InputStream $file -Algorithm SHA256).Hash
        Write-Output "DLL SHA256: $hash"
        $file.Position = 0
        $pe = [PEReader]::new($file, [PEStreamOptions]::PrefetchMetadata)
        try {
            $actual = @(Get-CombatSignature ([PEReaderExtensions]::GetMetadataReader($pe)))
        } finally { $pe.Dispose() }
    } finally { $file.Dispose() }

    $actual
    $expected = @(
        "_turnState : $combat.CombatTurnState"
        'IsInProgress : Boolean getter=True setter=False'
        "SetUpCombat($combat.CombatState) : Void"
        "SwitchFromPlayerToEnemySide($combat.CombatTurnState) : System.Threading.Tasks.Task"
    )
    if (Compare-Object $expected $actual -CaseSensitive) { throw 'Unrecognized CombatManager signatures' }
    if ($hash -cne $reviewed) { throw 'Unreviewed DLL fingerprint' }
} catch {
    Write-Output "UNKNOWN: $($_.Exception.Message)"
    exit 2
}

Write-Output 'KNOWN INCOMPATIBLE: Divine Construct writes absent CombatManager._state and read-only IsInProgress.'
Write-Output 'EndTurnAsync also passes Func<Task> instead of CombatTurnState. Stop before reset.'
exit 1
