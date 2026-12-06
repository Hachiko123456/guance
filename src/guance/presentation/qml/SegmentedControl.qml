import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

Rectangle {
    id: segRoot
    property var options: []
    property string currentValue: ""
    property bool compact: false
    property bool fillWidth: false
    signal selected(string value)

    implicitHeight: compact ? 30 : 34
    implicitWidth: row.implicitWidth + 6
    radius: Theme.radiusMd
    color: Theme.inset
    border.width: 1
    border.color: Theme.lineSubtle

    RowLayout {
        id: row
        anchors.fill: parent
        anchors.margins: 3
        spacing: 2

        Repeater {
            model: segRoot.options
            Button {
                id: segBtn
                required property var modelData
                objectName: modelData.objectName || ""
                readonly property bool isActive: String(modelData.value) === String(segRoot.currentValue)
                Layout.fillHeight: true
                Layout.fillWidth: segRoot.fillWidth
                implicitWidth: Math.max(segRoot.compact ? 44 : 52, btnLabel.implicitWidth + (segRoot.compact ? 14 : 20))
                text: modelData.label || ""
                focusPolicy: Qt.StrongFocus
                hoverEnabled: true
                Accessible.role: Accessible.Button
                Accessible.name: text
                onClicked: segRoot.selected(String(modelData.value))

                contentItem: Text {
                    id: btnLabel
                    text: segBtn.text
                    font.family: Theme.family
                    font.pixelSize: segRoot.compact ? 12 : 13
                    font.weight: segBtn.isActive ? Font.DemiBold : Font.Normal
                    color: segBtn.isActive ? Theme.accentText : (segBtn.hovered ? Theme.ink : Theme.muted)
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                    textFormat: Text.PlainText
                }

                background: Rectangle {
                    radius: Theme.radiusSm + 1
                    color: segBtn.isActive
                        ? Theme.accent
                        : (segBtn.hovered ? Theme.surfaceHover : "transparent")
                    Behavior on color { ColorAnimation { duration: 110 } }
                }
            }
        }
    }
}
