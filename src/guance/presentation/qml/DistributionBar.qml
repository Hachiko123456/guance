import QtQuick
import QtQuick.Layouts

ColumnLayout {
    id: barRoot
    property string label: ""
    property string valueText: ""
    property real ratio: 0.0
    property color fillColor: Theme.accent
    property bool highlightLabel: false

    Layout.fillWidth: true
    spacing: 4

    RowLayout {
        Layout.fillWidth: true
        spacing: 6
        Text {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            text: barRoot.label
            color: barRoot.highlightLabel ? Theme.accent : Theme.ink
            font.family: Theme.family
            font.pixelSize: 12
            font.weight: barRoot.highlightLabel ? Font.DemiBold : Font.Normal
            textFormat: Text.PlainText
            elide: Text.ElideRight
        }
        Text {
            text: barRoot.valueText
            color: Theme.muted
            font.family: Theme.family
            font.pixelSize: 11
            textFormat: Text.PlainText
        }
    }

    Rectangle {
        Layout.fillWidth: true
        implicitHeight: 6
        radius: 3
        color: Theme.inset
        clip: true

        Rectangle {
            anchors.left: parent.left
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            width: Math.max(barRoot.ratio > 0 ? 4 : 0, Math.round(parent.width * Math.max(0, Math.min(1, barRoot.ratio))))
            radius: 3
            color: barRoot.fillColor
            Behavior on width { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }
        }
    }
}
